"""Two loads, or two stores, of one register each that lie side by side in the scratchpad as one of two registers. The
vector unit's loads and stores have no offset beside their address, so each takes an instruction that makes its address:
a pair takes one. The core still issues a micro-op a register and the scratchpad serves each, and what computes on the
registers stays one instruction each.

A pair starts at an even register of its buffer, so no access is wanted by two. It is loaded where the first of the two
was and stored where the second was: nothing in between may write what is loaded then, or touch what is stored then."""
from .....dialect.pytorchsim import native
from .....support.vector_loops import build_two_shuffle

LOADS, STORES = ("affine.vector_load", "vector.transfer_read"), ("affine.vector_store", "vector.transfer_write")


def run(sched, blocks, reach):
    """The accesses of each of `blocks` paired that stand at most `reach` ops apart: the vector registers of the core, as
    a pair further apart holds a register for longer than the block takes to use them all."""
    sched.effects.kept, sched.effects.alike, sched.effects.roots, sched.forms = None, {}, {}, {}
    sched.ctx.keep_reads(False)
    for block in blocks:
        _pair(sched, block, reach)


def _pair(sched, block, reach):
    size, spans = sched.vlen // 8, native().Spans()
    # {root: {(the line of the span, register): (the place, the op)}} of those without their other half
    loads, stores = {}, {}
    for place, op in enumerate([o.operation for o in block.operations]):
        touch = sched.effects.touches(op, spans)
        if touch.nothing:
            continue
        if touch.unknown is not None or touch.signals or touch.waits or len(op.regions):
            loads, stores = {}, {}
            continue
        if not touch.mem:
            continue
        for a in touch.mem:
            for held, other in ((loads, 1), (stores, 0)):
                if a.writes or held is stores:
                    _forget(sched, held, a, size, other)
        a = touch.mem[0]
        if op.name not in LOADS + STORES or a.span is None or a.span[2] != size or a.span[1] % size or _is_masked(op):
            continue
        held, at = (stores if a.writes else loads).setdefault(a.root, {}), a.span[1] // size
        there, first = held.pop((a.span[0], at ^ 1), (-reach - 1, None))
        if (place - there > reach or _type(first) != _type(op)
                or a.writes and first.operands[0] == op.operands[0]):
            held[a.span[0], at] = place, op
        elif a.writes:
            _store(first, op, at % 2 == 0)
            _forget(sched, loads, a._replace(span=(a.span[0], (at ^ 1) * size, size)), size, 1)     # it is written here now
        else:
            _load(first, op, at % 2 == 0)


def _forget(sched, held, access, size, other):
    """Drops of `held` what `access` keeps from its place: those of whose own registers, or, `other` 1, the ones beside
    them, it may touch a byte."""
    for root in [r for r in held if r != access.root and sched.effects.may_alias(r, access.root)]:
        del held[root]
    mine = held.get(access.root)
    if not mine:
        return
    if access.span is None or any(line != access.span[0] for line, _ in mine):
        del held[access.root]
        return
    line, first, length = access.span
    for at in range(first // size, (first + length - 1) // size + 1):
        mine.pop((line, at ^ other), None)


def _is_masked(op):
    import mlir.ir as ir
    transfer = op.name.startswith("vector.")
    return transfer and len(op.operands) > 2 + len(ir.MemRefType(op.operands[op.name in STORES].type).shape)


def _type(op):
    import mlir.ir as ir
    return ir.VectorType((op.operands[0] if op.name in STORES else op.results[0]).type)


def _load(first, second, second_is_lower):
    """`first` and `second` read as one vector in the place of `first`."""
    import mlir.ir as ir
    ty = _type(first)
    n, elem = ty.shape[0], ty.element_type
    with ir.InsertionPoint(first), first.location:
        wide = _build_wide(first, list(first.operands), -n if second_is_lower else 0, [ir.VectorType.get([2 * n], elem)])
        got = wide.results[0]
        for op, at in ((first, n * second_is_lower), (second, n * (not second_is_lower))):
            op.results[0].replace_all_uses_with(build_two_shuffle(got, got, elem, list(range(at, at + n)), None))
    first.erase()
    second.erase()


def _store(first, second, second_is_lower):
    """What `first` and `second` write written as one vector in the place of `second`."""
    import mlir.ir as ir
    ty = _type(first)
    n = ty.shape[0]
    lower, upper = (second, first) if second_is_lower else (first, second)
    with ir.InsertionPoint(second), second.location:
        value = build_two_shuffle(lower.operands[0], upper.operands[0], ty.element_type, list(range(2 * n)), None)
        _build_wide(lower, [value, *list(lower.operands)[1:]], 0, [])
    first.erase()
    second.erase()


def _build_wide(op, operands, by, results):
    """`op` on `operands`, the access of a load starting `by` elements further along its buffer's last dimension."""
    import mlir.ir as ir
    from mlir.dialects import arith
    from .....support.ir_utils import attrs_of, const_index
    attributes = attrs_of(op)
    if "map" in attributes:
        m = ir.AffineMapAttr(attributes["map"]).value
        last = m.results[-1] + ir.AffineConstantExpr.get(by)
        attributes["map"] = ir.AffineMapAttr.get(ir.AffineMap.get(m.n_dims, m.n_symbols, [*list(m.results)[:-1], last]))
    elif by:
        at = len(ir.MemRefType(operands[0].type).shape)
        operands[at] = arith.AddIOp(operands[at], const_index(by)).result
    return ir.Operation.create(op.name, results=results, operands=operands, attributes=attributes)
