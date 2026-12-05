"""convert-pytorchsim-to-llvm, the machine-neutral steps: strided accesses to vp.strided intrinsics, the
scratchpad values a promoted loop forwards, the asserts out of the timed binary, and STANDARD_STEPS, the
registered MLIR -> LLVM-dialect passes. The ISA's own steps and the pass itself are codegen/<codegen>/'s."""

STANDARD_STEPS = [
    "convert-linalg-to-loops",
    "convert-vector-to-scf{full-unroll=true}",
    "lower-affine",
    "expand-strided-metadata",
    "finalize-memref-to-llvm",
    "func.func(lower-vector-multi-reduction)",
    "convert-vector-to-llvm",
    "convert-arith-to-llvm",
    "convert-math-to-llvm",
    "convert-scf-to-cf",
    "convert-cf-to-llvm",
    "convert-func-to-llvm",
    "convert-arith-to-llvm",
    "convert-index-to-llvm",
    "reconcile-unrealized-casts",
]

STANDARD_PIPELINE = "builtin.module(" + ",".join(STANDARD_STEPS) + ")"


def lower_strided_accesses(module):
    """Every pytorchsim.strided_load/store -> llvm.intr.experimental.vp.strided.load/store at the
    first element's byte address, `stride` elements apart, reading no more than `count`; the
    pointer is in SPAD_SPACE when the memref is, so a scratchpad access is a space-1 one."""
    from mlir.dialects import arith, llvm, memref
    from mlir.ir import (
        DenseElementsAttr, IndexType, InsertionPoint, IntegerAttr, IntegerType, Operation, ShapedType,
        VectorType)
    from ..utils.bank_layout import SPAD_SPACE, in_scratchpad
    from ..utils.ir_utils import elem_bytes, strides_and_offset, walk
    idx, i1, i32, i64 = (IndexType.get(), IntegerType.get_signless(1),
                         IntegerType.get_signless(32), IntegerType.get_signless(64))
    for op in [o for o in walk(module.operation)
               if o.name in ("pytorchsim.strided_load", "pytorchsim.strided_store")]:
        load = op.name == "pytorchsim.strided_load"
        vec = op.results[0] if load else op.operands[0]
        mem = op.operands[0 if load else 1]
        indices = list(op.operands)[1 if load else 2:]
        n = VectorType(vec.type).shape[0]
        esize = elem_bytes(VectorType(vec.type).element_type)
        so = strides_and_offset(mem)
        if so is None or ShapedType.get_dynamic_stride_or_offset() in list(so[0]) + [so[1]]:
            raise NotImplementedError(f"a strided access through a memref with no static layout: {op}")
        with InsertionPoint(op):
            def cst(ty, v):
                return arith.ConstantOp(ty, IntegerAttr.get(ty, v)).result
            off = cst(idx, so[1])
            for i, st in zip(indices, so[0]):
                off = arith.AddIOp(off, arith.MulIOp(i, cst(idx, st)).result).result
            addr = arith.AddIOp(memref.ExtractAlignedPointerAsIndexOp(mem).result,
                                arith.MulIOp(off, cst(idx, esize)).result).result
            space = SPAD_SPACE if in_scratchpad(mem.type) else 0
            ptr = llvm.IntToPtrOp(llvm.PointerType.get(space),
                                  arith.IndexCastOp(i64, addr).result).result
            mask = arith.ConstantOp(VectorType.get([n], i1), DenseElementsAttr.get_splat(
                VectorType.get([n], i1), IntegerAttr.get(i1, 1))).result
            tail = [cst(i64, IntegerAttr(op.attributes["stride"]).value * esize), mask,
                    cst(i32, min(IntegerAttr(op.attributes["count"]).value, n))]
            if load:
                got = Operation.create("llvm.intr.experimental.vp.strided.load",
                                       results=[vec.type], operands=[ptr] + tail).results[0]
                op.results[0].replace_all_uses_with(got)
            else:
                Operation.create("llvm.intr.experimental.vp.strided.store", results=[],
                                 operands=[vec, ptr] + tail)
        op.operation.erase()


_SPAD_READS = {"affine.vector_load": 0, "vector.transfer_read": 0}
_SPAD_WRITES = {"affine.vector_store": 1, "vector.transfer_write": 1}


def _spad_global(v):
    """(the scratchpad global `v` views, the view's (strides, offset) in elements or None when not
    static); None when `v` is no get_global or a reinterpret_cast of one."""
    from mlir.ir import FlatSymbolRefAttr, MemRefType, ShapedType
    from mlir.dialects import memref
    from ..utils.ir_utils import is_get_global, producer
    p = producer(v)
    if p is not None and isinstance(p.opview, memref.ReinterpretCastOp):
        if not is_get_global(producer(p.operands[0])):
            return None
    elif not is_get_global(p):
        return None
    root = p if is_get_global(p) else producer(p.operands[0])
    strides, offset = MemRefType(v.type).get_strides_and_offset()
    dyn = ShapedType.get_dynamic_stride_or_offset()
    known = None if dyn in strides or offset == dyn else (strides, offset)
    return FlatSymbolRefAttr(root.attributes["name"]).value, known


def _spad_access(op):
    """(the global, the place `(first byte, end byte, vector type)` or None when it is not known)
    of a whole-vector read or write of a scratchpad global; None for any other op."""
    import mlir.ir as ir
    from ..utils.ir_utils import const_int, elem_bits, eval_affine
    at = _SPAD_READS.get(op.name, _SPAD_WRITES.get(op.name))
    if at is None:
        return None
    found = _spad_global(op.operands[at])
    if found is None:
        return None
    name, layout = found
    vec = ir.VectorType(op.results[0].type if op.name in _SPAD_READS else op.operands[0].type)
    rank = ir.MemRefType(op.operands[at].type).rank
    rest = list(op.operands)[at + 1:]
    if op.name.startswith("affine."):
        m = ir.AffineMapAttr(op.attributes["map"]).value
        vals = [const_int(v) for v in rest]
        idx = None if None in vals else [eval_affine(e, vals[:m.n_dims], vals[m.n_dims:])
                                         for e in m.results]
    else:
        pad = 1 if op.name == "vector.transfer_read" else 0
        perm = ir.AffineMapAttr(op.attributes["permutation_map"]).value
        whole = (len(rest) == rank + pad
                 and perm == ir.AffineMap.get_minor_identity(perm.n_dims, len(perm.results))
                 and all(ir.BoolAttr(b).value for b in ir.ArrayAttr(op.attributes["in_bounds"])))
        idx = [const_int(v) for v in rest[:rank]] if whole else None
    bits = elem_bits(vec.element_type)
    if layout is None or idx is None or None in idx or vec.rank != 1 or bits % 8:
        return name, None
    strides, offset = layout
    first = (offset + sum(i * k for i, k in zip(idx, strides))) * bits // 8
    return name, (first, first + vec.shape[0] * bits // 8, str(vec))


def _escaped_globals(module, access):
    """The scratchpad globals some op other than a whole-vector access (`access`, by op) reaches (a
    DMA's pointer, a view this pass does not read): what they hold is never assumed."""
    from ..utils.ir_utils import is_get_global, walk
    out = set()
    for o in walk(module.operation):
        if not is_get_global(o):
            continue
        name = _spad_global(o.results[0])[0]
        todo = [o.results[0]]
        while todo:
            v = todo.pop()
            for use in v.uses:
                u = use.owner.operation if hasattr(use.owner, "operation") else use.owner
                if u.name == "memref.reinterpret_cast" and _spad_global(u.results[0]):
                    todo.append(u.results[0])
                elif u not in access or use.operand_number != (
                        _SPAD_READS.get(u.name, _SPAD_WRITES.get(u.name))):
                    out.add(name)
    return out


def forward_spad_values(module):
    """A read of a scratchpad place written or read before it in the same block, with nothing between that
    may touch that global, takes that value; a write a later one replaces unread, and every write of a global
    nothing reads, go. Escaped globals stay; the scan asks each op its access, as it erases ops."""
    from ..utils.ir_utils import walk
    access = {}
    for o in walk(module.operation):
        a = _spad_access(o)
        if a is not None:
            access[o] = a
    escaped = _escaped_globals(module, access)

    def scan(block):
        """Forwards in `block`; returns the globals its ops, nested ones too, touch."""
        known, pending, seen = {}, {}, set()
        for o in list(block.operations):
            o = o.operation
            inner = set()
            for region in o.regions:
                for b in region.blocks:
                    inner |= scan(b)
            acc = _spad_access(o)
            if acc is None:
                for g in inner:
                    known.pop(g, None)
                    pending.pop(g, None)
                seen |= inner
                continue
            g, place = acc
            seen.add(g)
            if g in escaped:
                continue
            if o.name in _SPAD_READS:
                if place is None:
                    pending.pop(g, None)
                    continue
                if g in pending:
                    pending[g].take_overlapping(place)
                hit = known[g].get(place) if g in known else None
                if hit is not None:
                    o.results[0].replace_all_uses_with(hit)
                    o.erase()
                    continue
                known.setdefault(g, _Places()).put(place, o.results[0])
                continue
            if place is None:
                known.pop(g, None)
                pending.pop(g, None)
                continue
            waiting = pending.setdefault(g, _Places())
            for q, w in waiting.take_overlapping(place):
                if q == place:
                    w.erase()
            waiting.put(place, o)
            if g in known:
                known[g].take_overlapping(place)
            known.setdefault(g, _Places()).put(place, o.operands[0])
        return seen

    for f in [o for o in walk(module.operation) if o.name == "func.func"]:
        for b in f.regions[0].blocks:
            scan(b)
    live = [(o, a) for o in walk(module.operation) if o.name in _SPAD_READS or o.name in _SPAD_WRITES
            for a in [_spad_access(o)] if a is not None]
    read = {a[0] for o, a in live if o.name in _SPAD_READS}
    for o, a in live:
        if o.name in _SPAD_WRITES and a[0] not in read | escaped:
            o.erase()


class _Places:
    """What a block knows of one global, by place `(first byte, end byte, type)`: found exactly, or
    every place a byte range overlaps, by the places' first bytes kept in order."""

    def __init__(self):
        self.at, self.firsts, self.longest = {}, [], 0

    def get(self, place):
        return self.at.get(place)

    def put(self, place, value):
        import bisect
        if place not in self.at:
            bisect.insort(self.firsts, (place[0], place))
            self.longest = max(self.longest, place[1] - place[0])
        self.at[place] = value

    def take_overlapping(self, place):
        """Every place overlapping `place`, removed, with its value."""
        import bisect
        lo = bisect.bisect_left(self.firsts, (place[0] - self.longest + 1,))
        hi = bisect.bisect_left(self.firsts, (place[1],))
        got = [(q, self.at[q]) for _, q in self.firsts[lo:hi] if _overlaps(q, place)]
        if got:
            drop = {q for q, _ in got}
            self.firsts = [x for x in self.firsts if x[1] not in drop]
            for q in drop:
                del self.at[q]
        return got


def _overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def _remove_asserts(module):
    """Every cf.assert out of the timed binary: gem5 runs it over data no one reads, where an index or a value
    check of the real data would fail and end the run before its last dump."""
    from ..utils.ir_utils import walk
    for op in [o for o in walk(module.operation) if o.name == "cf.assert"]:
        op.operation.erase()


