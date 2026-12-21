"""host-legalize-vectors: each elementwise vector loop of pytorchsim-vectorize walked in chunks of CHUNK_REGISTERS host
vector registers (contract/host_cpu's vector_bits) and its remainder by a copy of the loop at the remainder's width, so
llc emits a loop of register-sized instructions, not one straight line per row. A loop it cannot read stays whole."""
from mlir.dialects import affine, arith, vector
from mlir.ir import (
    AffineAddExpr, AffineBinaryExpr, AffineConstantExpr, AffineDimExpr, AffineMap, AffineMapAttr, BlockArgument,
    DenseElementsAttr, IndexType, InsertionPoint, IntegerAttr, MemRefType, Operation, VectorType)

from ....contract import host_cpu
from ....support.bank_layout import bank_strides
from ....support.ir_utils import elem_bits, funcs, loop_bounds, op_of, producer, walk
from ....support.math_ops import is_elementwise
from ....support.passes import pass_name
from ....support.vector_loops import VECTOR_LOOP, get_vector
from ...target_independent.vectorize import REDUCE_LOOP

NAME = pass_name(__name__)
CHUNK_REGISTERS = 4
"""Registers a chunk of the widest element type fills: four independent instructions per op and trip, measured faster
than one register (prefill_silu_slice, combine03) and still a loop llc does not unroll into a row."""

_AFFINE_ACCESS = {"affine.vector_load": 1, "affine.vector_store": 2}
_ACCESS = {"vector.load": 1, "vector.store": 2, "pytorchsim.strided_load": 1, "pytorchsim.strided_store": 2}
_SHAPED = ("vector.broadcast", "vector.step", "pytorchsim.lane_id", "affine.for", "affine.yield") + \
    tuple(_AFFINE_ACCESS) + tuple(_ACCESS)


def run(module, **_):
    """Every vector loop not folding a reduce, wider than its chunk, walked by chunks."""
    bits = host_cpu.TARGETS[host_cpu.arch()]["vector_bits"]
    for func in funcs(module):
        for lp in [o for o in walk(func.operation)
                   if o.name == "affine.for" and VECTOR_LOOP in o.attributes and REDUCE_LOOP not in o.attributes]:
            _legalize(lp, bits)
    return module


def _legalize(lp, bits):
    """`lp` at the chunk width when every op it holds keeps each element apart and reaches it from the loop's
    index; the elements past the last whole chunk by a clone of `lp` after it."""
    lo, hi, step = loop_bounds(lp)
    if lo is None or hi is None or len(lp.operands) or (hi - lo) % step:
        return
    inside = walk(lp)
    widest = _widest_bits(lp, inside, step, hi)
    if widest is None:
        return
    width = CHUNK_REGISTERS * bits // widest
    if step <= width:
        return
    iv = lp.regions[0].blocks[0].arguments[0]
    rows = {n for n in (_row_wrap(op, iv, hi) for op in inside if op.name in _AFFINE_ACCESS) if n}
    if rows:
        n = rows.pop()
        if rows or lo or hi % n or n % width:
            return
        _nest_rows(lp, n, hi)
        lo, hi = 0, n
    tail = (hi - lo) % width
    if tail:
        rest = lp.clone(InsertionPoint(lp)).operation
        rest.move_after(lp)
        _resize(rest, hi - tail, hi, step, tail)
    _resize(lp, lo, hi - tail, step, width)


def _widest_bits(lp, inside, step, hi):
    """The widest element of a vector<`step`> `lp` holds, or None when an op of it mixes elements, or reads the
    loop's index otherwise than as an access's position or the base of a vector.step."""
    iv = lp.regions[0].blocks[0].arguments[0]
    widest = 1
    for op in inside:
        vals = list(op.operands) + list(op.results) + [a for r in op.regions for b in r.blocks for a in b.arguments]
        wide = [v for v in vals if get_vector(v) and get_vector(v)[0] == step]
        if op.name == "affine.for" and REDUCE_LOOP in op.attributes:
            return None
        if not wide:
            if iv in list(op.operands) or (any(_is_vector(v) and not get_vector(v) for v in vals)):
                return None
            continue
        if not (is_elementwise(op.name) or op.name in _SHAPED):
            return None
        if any(_is_vector(v) and v not in wide and not (op.name == "vector.broadcast" and v == op.operands[0])
               for v in vals):
            return None
        if op.name == "arith.constant" and not DenseElementsAttr(op.attributes["value"]).is_splat:
            return None
        if (iv in list(op.operands) or op.name in _ACCESS or op.name in _AFFINE_ACCESS) and not _reads_iv(op, iv, hi):
            return None
        if op.name == "vector.step" and not all(_adds_to_iv(u.owner, iv) for u in op.results[0].uses):
            return None
        if any(v in wide and _outside(v, lp) and not _rebuildable(v) for v in op.operands):
            return None
        widest = max(widest, *(elem_bits(get_vector(v)[1]) for v in wide))
    return widest


def _is_vector(v):
    try:
        VectorType(v.type)
        return True
    except (TypeError, ValueError):
        return False


def _outside(v, lp):
    """Whether `v` is made outside loop `lp`."""
    o = op_of(v.owner.owner if isinstance(v, BlockArgument) else v.owner)
    while o is not None:
        if o == lp:
            return False
        o = op_of(o.parent) if o.parent is not None else None
    return True


def _adds_to_iv(op, iv):
    """Whether `op` adds a broadcast of `iv` to its other operand."""
    return op.name == "arith.addi" and any(
        producer(x) is not None and producer(x).name == "vector.broadcast" and producer(x).operands[0] == iv
        for x in op.operands)


def _reads_iv(op, iv, hi):
    """Whether `op` reads `iv` (below `hi`) as an access's position (its own axis, every axis after it of size 1 or the
    access's stride that axis's, so a chunk later along the vector is that much later along the axis, within the axis or
    running on over the axis before it, _row_wrap), or as a broadcast every user adds to a step."""
    if op.name == "vector.broadcast":
        return all(_adds_to_iv(u.owner, iv) and any(producer(x) is not None and producer(x).name == "vector.step"
                                                    for x in u.owner.operands) for u in op.results[0].uses)
    if op.name in _ACCESS:
        first = _ACCESS[op.name]
        idx = list(op.operands)[first:]
        if idx.count(iv) != 1:
            return False
        mem = op.operands[first - 1]
        if op.name.startswith("pytorchsim.strided"):
            try:
                if bank_strides(mem)[idx.index(iv)] != IntegerAttr(op.attributes["stride"]).value:
                    return False
            except ValueError:
                return False
        shape = MemRefType(mem.type).shape
        return shape[idx.index(iv)] >= hi and all(s == 1 for s in shape[idx.index(iv) + 1:])
    if op.name in _AFFINE_ACCESS:
        at = _iv_axis(op, iv)
        shape = MemRefType(op.operands[_AFFINE_ACCESS[op.name] - 1].type).shape
        return at is not None and all(s == 1 for s in shape[at + 1:]) and (shape[at] >= hi or _row_wrap(op, iv, hi))
    return False


def _iv_axis(op, iv):
    """The axis affine access `op` indexes by `iv` alone, when no other result reads it, else None."""
    first = _AFFINE_ACCESS[op.name]
    m = AffineMapAttr(op.attributes["map"]).value
    args = list(op.operands)[first:]
    dims = [d for d, a in enumerate(args[:m.n_dims]) if a == iv]
    if len(dims) != 1 or iv in args[m.n_dims:]:
        return None
    at = [k for k, e in enumerate(m.results) if _uses_dim(e, dims[0])]
    return at[0] if len(at) == 1 and isinstance(m.results[at[0]], AffineDimExpr) else None


def _row_wrap(op, iv, hi):
    """The size of the axis affine access `op` walks by `iv` past that axis's end, the vector running on over the axis
    before it: over the lane rows, or over an axis inside the row that it starts at 0 and does not leave; else None."""
    at = _iv_axis(op, iv)
    shape = MemRefType(op.operands[_AFFINE_ACCESS[op.name] - 1].type).shape
    if at is None or at == 0 or shape[at] >= hi:
        return None
    before = AffineMapAttr(op.attributes["map"]).value.results[at - 1]
    starts = isinstance(before, AffineConstantExpr) and before.value == 0
    if at > 1 and not (starts and hi <= shape[at - 1] * shape[at]):
        return None
    return shape[at]


def _nest_rows(lp, n, hi):
    """`lp` (from 0 to `hi`, a multiple of `n`) as a loop over the `n` columns of one lane row inside a loop over the
    rows: an access running on over the axis before its own (_row_wrap) adds the row to that axis, any other reader of
    the index reads the element's position, row * n + column."""
    iv = lp.regions[0].blocks[0].arguments[0]
    wraps = [(op, _iv_axis(op, iv)) for op in walk(lp) if op.name in _AFFINE_ACCESS and _row_wrap(op, iv, hi)]
    with InsertionPoint(lp), lp.location:
        outer = affine.AffineForOp(0, hi // n, 1)
        with InsertionPoint(outer.body):
            affine.AffineYieldOp([])
    lp.move_before(op_of(outer.body.operations[0]))
    row = outer.induction_variable
    with InsertionPoint.at_block_begin(lp.regions[0].blocks[0]), lp.location:
        at = AffineMap.get(2, 0, [AffineDimExpr.get(0) * n + AffineDimExpr.get(1)])
        pos = Operation.create("affine.apply", results=[IndexType.get()], operands=[row, iv],
                               attributes={"map": AffineMapAttr.get(at)}).results[0]
    for op, at in wraps:
        first = _AFFINE_ACCESS[op.name]
        m = AffineMapAttr(op.attributes["map"]).value
        args = list(op.operands)
        res = list(m.results)
        res[at - 1] = AffineAddExpr.get(res[at - 1], AffineDimExpr.get(m.n_dims))
        attrs = dict(op.attributes.items())
        attrs["map"] = AffineMapAttr.get(AffineMap.get(m.n_dims + 1, m.n_symbols, res))
        with InsertionPoint(op), op.location:
            new = Operation.create(op.name, results=[r.type for r in op.results], attributes=attrs,
                                   operands=args[:first + m.n_dims] + [row] + args[first + m.n_dims:])
        for old, made in zip(op.results, new.results):
            old.replace_all_uses_with(made)
        op.erase()
    for use in list(iv.uses):
        owner = op_of(use.owner)
        if owner != op_of(pos.owner) and not (owner.name in _AFFINE_ACCESS and row in list(owner.operands)):
            owner.operands[use.operand_number] = pos
    if not list(pos.uses):
        op_of(pos.owner).erase()
    _set_bounds(lp, 0, n, IntegerAttr(lp.attributes["step"]).value)


def _set_bounds(lp, lo, hi, step):
    lp.attributes["lowerBoundMap"] = AffineMapAttr.get(AffineMap.get_constant(lo))
    lp.attributes["upperBoundMap"] = AffineMapAttr.get(AffineMap.get_constant(hi))
    lp.attributes["step"] = IntegerAttr.get(lp.attributes["step"].type, step)


def _uses_dim(e, d):
    if isinstance(e, AffineDimExpr):
        return e.position == d
    if isinstance(e, AffineBinaryExpr):
        return _uses_dim(e.lhs, d) or _uses_dim(e.rhs, d)
    return False


def _rebuildable(v):
    """Whether `v`, made outside the loop, is a splat constant or a broadcast of a narrower value, which a chunk
    rebuilds at its own width."""
    if isinstance(v, BlockArgument):
        return False
    o = op_of(v.owner)
    if o.name == "arith.constant":
        return DenseElementsAttr(o.attributes["value"]).is_splat
    src = get_vector(o.operands[0])
    return o.name == "vector.broadcast" and (src is None or src[0] == 1)


def _resize(lp, lo, hi, step, width):
    """`lp` from `lo` to `hi` by `width`, its vector<`step`> values vector<`width`>: a constant or a value made outside
    rebuilt at that width, a strided access moving `width` elements."""
    _set_bounds(lp, lo, hi, width)
    inside = walk(lp)
    crossers = [(op, k, v) for op in inside for k, v in enumerate(op.operands)
                if get_vector(v) and get_vector(v)[0] == step and _outside(v, lp)]
    rebuilt = []
    for op, k, v in crossers:
        made = next((new for old, new in rebuilt if old == v), None)
        if made is None:
            with InsertionPoint(lp), lp.location:
                made = _rebuild(producer(v), width)
            rebuilt.append((v, made))
        op.operands[k] = made
    for op in inside:
        if op.name == "arith.constant" and get_vector(op.results[0]) and get_vector(op.results[0])[0] == step:
            with InsertionPoint(op), op.location:
                op.results[0].replace_all_uses_with(_rebuild(op, width))
            op.erase()
            continue
        if op.name.startswith("pytorchsim.strided") and IntegerAttr(op.attributes["count"]).value == step:
            op.attributes["count"] = IntegerAttr.get(op.attributes["count"].type, width)
        for v in list(op.results) + [a for r in op.regions for b in r.blocks for a in b.arguments]:
            got = get_vector(v)
            if got and got[0] == step:
                v.set_type(VectorType.get([width], got[1]))
    for old, _ in rebuilt:
        if not list(old.uses):
            producer(old).erase()


def _rebuild(o, width):
    """`o`'s splat constant or broadcast at vector<`width`>."""
    vt = VectorType.get([width], get_vector(o.results[0])[1])
    if o.name == "arith.constant":
        dense = DenseElementsAttr(o.attributes["value"])
        return arith.ConstantOp(vt, DenseElementsAttr.get_splat(vt, dense.get_splat_value())).result
    return vector.BroadcastOp(vt, o.operands[0]).result
