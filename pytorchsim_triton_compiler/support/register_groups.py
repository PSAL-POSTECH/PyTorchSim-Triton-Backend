"""register_groups: the register groups a lane's own row is held in on RVV -- the LMULs a group takes
(GROUPS), the group a row of n elements fits (register_group), the integer element a value is moved as
(integer_view), and the registers a run of ops keeps live at once (registers_live); a row no group holds
is refused (LaneBroadcastRefused, LaneReductionRefused)."""

GROUPS = (1, 2, 4, 8)


class LaneBroadcastRefused(Exception):
    """A lane value's broadcast no register group takes: refused, never scalarized."""


class LaneReductionRefused(Exception):
    """A lane reduction no RVV instruction or register group takes: refused, never scalarized."""


def integer_view(elem):
    """(the integer element a lane value of `elem` is gathered as, the cast there, the cast back)."""
    from mlir.dialects import arith
    from mlir.ir import BF16Type, F16Type, F32Type, F64Type, IndexType, IntegerType
    if isinstance(elem, IndexType):
        return IntegerType.get_signless(64), arith.IndexCastOp, arith.IndexCastOp
    if isinstance(elem, IntegerType) and elem.width == 1:
        return IntegerType.get_signless(8), arith.ExtUIOp, arith.TruncIOp
    if isinstance(elem, IntegerType) and elem.width in (8, 16, 32, 64):
        return elem, None, None
    if isinstance(elem, (BF16Type, F16Type, F32Type, F64Type)):
        return IntegerType.get_signless(elem.width), arith.BitcastOp, arith.BitcastOp
    raise LaneBroadcastRefused(f"a lane value of element type {elem} has no integer view to gather")


def register_group(n, bits, vlen):
    """(next_pow2(n), the LMUL of the group that holds that many `bits`-bit elements at `vlen`)."""
    whole = 1 << (n - 1).bit_length()
    m = next((m for m in GROUPS if whole * bits <= m * vlen), None)
    if m is None:
        raise LaneBroadcastRefused(
            f"a lane value broadcast to {n} x i{bits} needs {whole * bits // vlen} registers at "
            f"VLEN {vlen}, above one LMUL-{GROUPS[-1]} group")
    return whole, m


def _reuses_operand(o, regs):
    """Whether the result of `o`, one instruction, may take the registers of an operand it reads last (OrderBlock.cpp
    reusesOperand): every operand holds as many (`regs`) as the result, none is widened, and the result is not one its
    only reader, an op under a mask, is merged with."""
    from mlir.ir import VectorType
    from .ir_utils import elem_bits, op_of
    from .math_ops import RVV_MATH
    if not (o.name.startswith("arith.") or o.name in RVV_MATH):
        return False

    def bits(v):
        return elem_bits(VectorType(v.type).element_type)
    got, readers = o.results[0], {op_of(u.owner) for u in o.results[0].uses}
    merged = len(readers) == 1 and any(regs(v) and bits(v) == 1 for v in readers.pop().operands)
    return not merged and all(regs(v) == regs(got) and not 1 < bits(v) < bits(got) for v in o.operands if regs(v))


def registers_live(ops, carried, words, vlen, free=lambda v: False):
    """The most vector registers `ops` (in order), with their loops' bodies, keep live at once, `carried` (throughout,
    as often as listed) and what they read from outside included: a value is `words` elements (an index 64 bits, a mask one
    register) from its op to its last reader, whose result may take its place (_reuses_operand); one `free`, none."""
    from mlir.ir import BlockArgument, IndexType, VectorType
    from ..pipeline.target_independent.mark_runtime_attributes import PLUMBING, RECORDS
    from .ir_utils import elem_bits, producer, walk
    ops = [o for o in ops if o.name not in RECORDS and PLUMBING not in o.attributes]

    def regs(v):
        if not isinstance(v.type, VectorType) or VectorType(v.type).shape == [1] or free(v):
            return 0
        e = VectorType(v.type).element_type
        bits = 64 if isinstance(e, IndexType) else elem_bits(e)
        return -(-words * bits // vlen)

    whole = set(carried)

    def peak(ops):
        under = [{v for x in walk(o) for v in x.operands} for o in ops]
        last = {v: i for i, o in enumerate(ops) for v in (*o.operands, *under[i])}
        most = 0
        for i, o in enumerate(ops):
            held = {r for x in ops[:i + 1] for r in x.results if last.get(r, -1) >= i and r not in whole}
            bodies = [b for region in o.regions for b in region.blocks]
            if bodies:
                held -= {*o.results, *(v for v in o.operands if last[v] == i and v not in under[i])}
            elif any(regs(r) for r in o.results if r in held) and _reuses_operand(o, regs):
                held.discard(next((v for v in o.operands if v in held and regs(v) and last[v] == i
                                   and producer(v).parent == o.parent), None))
            most = max(most, sum(map(regs, held)) + max(
                (sum(map(regs, b.arguments)) + peak([x.operation for x in b.operations]) for b in bodies), default=0))
        return most
    every = [x for o in ops for x in (o, *walk(o))]
    made = {r for o in every for r in o.results}
    outside = {v for o in every for v in o.operands
               if v not in made and not isinstance(v, BlockArgument) and isinstance(v.type, VectorType)}
    return peak(ops) + sum(map(regs, outside)) + sum(map(regs, carried))
