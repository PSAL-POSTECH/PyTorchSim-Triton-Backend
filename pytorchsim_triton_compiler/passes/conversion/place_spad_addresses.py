"""place-spad-addresses: the long blocks of a module schedule_vpu_blocks ordered cut into short ones, and the address
of each vector load and store at a place known here made a few instructions before it.

A vector load takes its address from a register and no offset, so llc writes the addition right before it, and the
in-order core issues nothing behind an addition until the next cycle. Within one block llc also makes one of the
equal addresses and holds it from the first use to the last. So an address is made as an offset from an anchor -- a
buffer's start, or a page of it -- that an earlier piece of the block made: an addition llc leaves where it stands."""
import re

import mlir.ir as ir

# The instructions a piece holds, the fewest a block is cut from, how many before its use an address is made, the
# pieces an anchor is kept over without a use, and the bytes an addition's immediate reaches either way.
PIECE, SHORT, LEAD, KEPT, REACH = 400, 24, 8, 2, 2048

PLACED = "pytorchsim.addresses_placed"
"""The module attribute this pass leaves: the build then keeps llc from uniting the addresses again."""

SPAD_SPACE = 1
_DYNAMIC = -2 ** 31
_FREE = {"llvm.mlir.constant", "llvm.mlir.addressof", "llvm.mlir.poison", "llvm.mlir.undef", "llvm.mlir.zero",
         "llvm.insertvalue", "llvm.extractvalue"}


def run(module, **_):
    """Every long block of a BLOCK_ORDER `module` with a fixed address cut, its addresses placed; whether one was."""
    from ...targets.tpu.schedule_vpu_blocks import BLOCK_ORDER
    if BLOCK_ORDER not in module.operation.attributes:
        return False
    known, done = _Known(), False
    for f in [o.operation for o in module.body.operations]:
        if f.name == "llvm.func":
            for block in list(f.regions[0].blocks):
                done |= _place(block, known)
    if done:
        module.operation.attributes[PLACED] = ir.UnitAttr.get(module.context)
    return done


def _place(block, known):
    """`block` cut into pieces of PIECE instructions and its fixed addresses placed; False for a short one
    and for one with none."""
    ops = [o.operation for o in block.operations]
    real = [o for o in ops[:-1] if o.name not in _FREE and not known.computed(o)]
    if len(real) <= SHORT:
        return False
    pieces = [[]] + [real[k:k + PIECE] for k in range(0, len(real), PIECE)]
    wanted = [[_fixed_address(o, known) for o in piece] for piece in pieces]
    if not any(want for piece in wanted for want in piece):
        return False
    entry = _cut(block, ops, [piece[0] for piece in pieces[1:]])
    anchors = {}                                          # (buffer, page) -> [the pointer, the last piece it served]
    for k in range(1, len(pieces)):
        made = 0
        for p, (op, want) in enumerate(zip(pieces[k], wanted[k])):
            if want is None:
                continue
            at, buffer, byte = want
            page = (byte + REACH) // (2 * REACH) * (2 * REACH)
            held = anchors.get((buffer, page))
            if held is None or held[1] < k - KEPT:
                held = anchors[buffer, page] = [None, k]
                near = pieces[k - 1][max(0, len(pieces[k - 1]) - 1 - 3 * made)] if k > 1 else entry
                held[0] = _anchor(near, op.operands[at].type, buffer, page)
                made += 1
            held[1] = k
            with ir.InsertionPoint(pieces[k][max(0, p - LEAD)]), op.location:
                op.operands[at] = _offset(held[0], byte - page)
    return True


def _cut(block, ops, starts):
    """`ops` of `block` moved into a new block from each of `starts` on, each block branching to the next;
    the first branch."""
    blocks, starts = [block], set(starts)
    for o in ops:
        if o in starts:
            blocks.append(blocks[-1].create_after())
        if len(blocks) > 1:
            blocks[-1].append(o)
    branches = []
    for here, after in zip(blocks, blocks[1:]):
        with ir.InsertionPoint(here), ops[-1].location:
            branches.append(ir.Operation.create("llvm.br", successors=[after]))
    return branches[0]


def _anchor(before, pointer, buffer, page):
    """`buffer` + `page` made ahead of `before`: a value llc cannot see through, so that it keeps the additions
    from it."""
    with ir.InsertionPoint(before), before.location:
        start = ir.Operation.create("llvm.mlir.addressof", results=[pointer], attributes={
            "global_name": ir.FlatSymbolRefAttr.get(buffer)}).results[0]
        return ir.Operation.create("llvm.intr.launder.invariant.group", results=[pointer],
                                   operands=[_offset(start, page)]).results[0]


def _offset(base, by):
    """The pointer `by` bytes past `base`."""
    return ir.Operation.create("llvm.getelementptr", results=[base.type], operands=[base], attributes={
        "rawConstantIndices": ir.DenseI32ArrayAttr.get([by]),
        "elem_type": ir.TypeAttr.get(ir.IntegerType.get_signless(8))}).results[0]


def _fixed_address(op, known):
    """(operand, buffer, byte) where `op` is a vector load or store of a scratchpad place known here."""
    if op.name == "llvm.load":
        at, value = 0, op.results[0]
    elif op.name == "llvm.store":
        at, value = 1, op.operands[0]
    else:
        return None
    place = known.value(op.operands[at]) if isinstance(value.type, ir.VectorType) else None
    return (at, *place) if isinstance(place, tuple) else None


class _Known:
    """The integers, scratchpad pointers (buffer, byte) and memref descriptors ({position: value}) that are
    constants of the module."""

    def __init__(self):
        self._of = {}

    def computed(self, op):
        """Whether `op`'s result is one of them: no instruction is made for it."""
        return len(op.results) == 1 and self.value(op.results[0]) is not None

    def value(self, v):
        """What `v` is, or None."""
        if v not in self._of:
            self._of[v] = self._evaluate(v.owner) if isinstance(v, ir.OpResult) else None
        return self._of[v]

    def _evaluate(self, op):
        op = getattr(op, "operation", op)
        a = op.attributes
        if op.name == "llvm.mlir.constant":
            return a["value"].value if isinstance(a["value"], ir.IntegerAttr) else None
        if op.name == "llvm.mlir.addressof":
            spad = op.results[0].type == ir.Type.parse(f"!llvm.ptr<{SPAD_SPACE}>")
            return (a["global_name"].value, 0) if spad else None
        if op.name in ("llvm.mlir.poison", "llvm.mlir.undef"):
            return {} if str(op.results[0].type).startswith("!llvm.struct") else None
        if op.name in ("llvm.add", "llvm.sub", "llvm.mul"):
            x, y = map(self.value, op.operands)
            if not (isinstance(x, int) and isinstance(y, int)):
                return None
            return x + y if op.name == "llvm.add" else x - y if op.name == "llvm.sub" else x * y
        if op.name == "llvm.insertvalue":
            held, value = map(self.value, op.operands)
            return None if held is None else {**held, tuple(a["position"]): value}
        if op.name == "llvm.extractvalue":
            held = self.value(op.operands[0])
            return None if held is None else held.get(tuple(a["position"]))
        if op.name == "llvm.getelementptr":
            return self._moved(op)
        return None

    def _moved(self, op):
        """A getelementptr's pointer, or None."""
        base, *rest = map(self.value, op.operands)
        rest = iter(rest)
        steps = [next(rest) if i == _DYNAMIC else i for i in op.attributes["rawConstantIndices"]]
        if not isinstance(base, tuple) or not all(isinstance(i, int) for i in steps):
            return None
        shape, each = _array(op.attributes["elem_type"].value)
        if each is None or len(steps) > len(shape) + 1:
            return None
        byte, size = base[1], each
        for n in shape:
            size *= n
        for i, n in zip(steps, [*shape, None]):
            byte += i * size
            size = size // n if n else size
        return base[0], byte


def _array(t):
    """An LLVM array type's extents and its element's bytes; None for an element of no whole bytes."""
    *shape, element = re.sub(r"(!llvm\.)?array<|>", "", str(t)).split(" x ")
    bits = re.fullmatch(r"(?:i|f|bf)(\d+)", element)
    return [int(n) for n in shape], int(bits[1]) // 8 if bits and int(bits[1]) % 8 == 0 else None
