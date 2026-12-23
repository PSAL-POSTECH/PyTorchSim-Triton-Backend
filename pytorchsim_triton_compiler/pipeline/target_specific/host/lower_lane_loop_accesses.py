"""host-lower-lane-loop-accesses: the one place the host knows the lane-minor order vectorize assumes: tile row r is lane r % lanes, lane_row
r // lanes. An access in a lane loop reads row lane_row * lanes + lane, a vector along the lane rows is strided, and a reshape of the first
axis permutes elements (expand [A*L, t] to [L, A, t] reads [i, m, t] at [m*L + i, t])."""
from math import prod

from mlir.dialects import arith, memref, vector
from mlir.ir import (
    AffineConstantExpr, AffineDimExpr, AffineMap, AffineMapAttr, ArrayAttr, DenseI64ArrayAttr, Attribute, IndexType,
    InsertionPoint, IntegerAttr, IntegerType, MemRefType, Operation, ShapedType, VectorType)

from ....support.bank_layout import in_scratchpad, is_uniform
from ....support.ir_utils import loop_bounds, producer, strides_and_offset, walk
from ....support.passes import pass_name
from . import tiles as tl

NAME = pass_name(__name__)
_ACCESS = {
    "affine.vector_load": (0, False), "affine.load": (0, False), "memref.load": (0, False), "vector.load": (0, False),
    "vector.transfer_read": (0, False), "pytorchsim.strided_load": (0, False),
    "affine.vector_store": (1, True), "affine.store": (1, True), "memref.store": (1, True),
    "vector.store": (1, True), "vector.transfer_write": (1, True), "pytorchsim.strided_store": (1, True)}
_AFFINE = ("affine.vector_load", "affine.vector_store", "affine.load", "affine.store")
_PLAIN = _AFFINE + ("memref.load", "memref.store", "vector.load", "vector.store")
_RESHAPE = ("memref.expand_shape", "memref.collapse_shape")


def _indices(op, mem, first):
    """The index values an access reads from operand `first` on: an affine access applies its map."""
    rest = list(op.operands)[first:]
    if not op.name.startswith("affine."):
        return rest[:MemRefType(mem.type).rank]
    m = AffineMapAttr(op.attributes["map"]).value
    out = []
    for e in m.results:
        if isinstance(e, AffineDimExpr):
            out.append(rest[e.position])
        elif isinstance(e, AffineConstantExpr):
            out.append(tl.cst(e.value))
        else:
            out.append(Operation.create("affine.apply", results=[IndexType.get()], operands=rest, attributes={
                "map": AffineMapAttr.get(AffineMap.get(m.n_dims, m.n_symbols, [e]))}).results[0])
    return out


def _span(op, store):
    """(elements an access of a row-major tile reaches from its first, elements it moves): a strided access moves its
    `count` elements `stride` apart, any other its vector's elements one after the other."""
    if op.name.startswith("pytorchsim.strided"):
        count, stride = (IntegerAttr(op.attributes[k]).value for k in ("count", "stride"))
        return (count - 1) * stride + 1, count
    ty = (op.operands[0] if store else op.results[0]).type
    try:
        n = prod(VectorType(ty).shape)
    except (TypeError, ValueError):
        n = 1
    return n, n


def _row_size(mem):
    """How many elements one row of a tile spans in memory: its first stride when that is larger than the row's
    own size (a view of a wider buffer), else the size."""
    so = strides_and_offset(mem.type)
    own = prod(MemRefType(mem.type).shape[1:])
    return max(own, so[0][0]) if so is not None and so[0][0] > 0 else own


def _perm(op):
    """(kind, L, M, T) of a reshape that merges or splits the first axis of a non-uniform tile, else None: L is the lane
    side's size, M the other first-group axes' product, T the elements after the first group."""
    if op.name not in _RESHAPE or not in_scratchpad(op.results[0].type) or is_uniform(op.results[0]):
        return None
    src, out = (list(MemRefType(v.type).shape) for v in (op.operands[0], op.results[0]))
    if src[0] == out[0]:
        return None
    n = len(ArrayAttr(ArrayAttr(op.attributes["reassociation"])[0]))
    if op.name == "memref.expand_shape":
        return "expand", out[0], prod(out[1:n]), prod(src[1:])
    return "collapse", src[0], prod(src[1:n]), prod(out[1:])


def _chain(mem):
    """(the buffer `mem` is a view of through reshapes of the lane axis, those reshapes nearest first, the subviews
    above the first reshape nearest first, that reshape's shape), or None where there is none. A subview below a
    reshape would need its coordinates unravelled."""
    v, perms, subs, below, first = mem, [], [], [], None
    while (o := producer(v)) is not None and (o.name in _RESHAPE or o.name == "memref.subview"):
        if o.name == "memref.subview":
            (subs if first is None else below).append(o)
        else:
            first = o if first is None else first
            if _perm(o):
                perms.append(_perm(o))
        v = o.operands[0]
    if not perms:
        return None
    if below:
        raise NotImplementedError(f"{NAME}: a subview below a reshape of the lane axis: {below[0]}")
    top = list(MemRefType(first.results[0].type).shape)
    if not all(strides_and_offset(t) == ([prod(top_shape[k + 1:]) for k in range(len(top_shape))], 0)
               for t in (first.results[0].type, v.type) for top_shape in [list(MemRefType(t).shape)]):
        raise NotImplementedError(f"{NAME}: a reshape of the lane axis of a tile that is not contiguous: {first}")
    return v, perms, subs, top


def _through(sv, idx, d):
    """`idx` (coordinates) and `d` (their steps) of subview `sv`'s result as the source's."""
    dyn = ShapedType.get_dynamic_stride_or_offset()
    ops = list(sv.operands)[1:]
    mixed = []
    for name in ("static_offsets", "static_sizes", "static_strides"):
        row = []
        for x in DenseI64ArrayAttr(sv.attributes[name]):
            row.append(ops.pop(0) if x == dyn else x)
        mixed.append(row)
    offs, sizes, strs = mixed
    if any(not isinstance(x, int) for x in strs + sizes):
        raise NotImplementedError(f"{NAME}: a dynamic size or stride of a subview of a reshaped lane axis: {sv}")
    rank, j, out, step = len(MemRefType(sv.results[0].type).shape), 0, [], []
    for a, off in enumerate(offs):
        keep = j < rank and not (sizes[a] == 1 and len(offs) - a > rank - j)
        x = tl.cst(off) if isinstance(off, int) else off
        if keep:
            y = idx[j] if strs[a] == 1 else arith.MulIOp(idx[j], tl.cst(strs[a])).result
            x = y if isinstance(off, int) and off == 0 else arith.AddIOp(x, y).result
        out.append(x)
        step.append(d[j] * strs[a] if keep else 0)
        j += keep
    return out, step


def _resolve(chain, idx, axis, delta):
    """(the unreshaped tile, the indices in it of the element a view reads at `idx`, the distance in its elements of
    the next, `delta` further along `axis`)."""
    root, perms, subs, top = chain
    d = [0] * len(idx)
    d[axis] = delta
    for sv in subs:
        idx, d = _through(sv, idx, d)
    strides = [prod(top[k + 1:]) for k in range(len(top))]
    u, step = tl.cst(0), sum(x * st for x, st in zip(d, strides))
    for i, st in zip(idx, strides):
        u = arith.AddIOp(u, arith.MulIOp(i, tl.cst(st)).result).result
    for p in perms:
        u, step = _flat(p, u), _step(p, step)
    return root, tl.delinear(u, list(MemRefType(root.type).shape)), step


def _flat(perm, u):
    """The offset in the unreshaped tile of offset `u` in the reshaped one."""
    kind, lanes, mid, tail = perm
    q = arith.DivUIOp(u, tl.cst(tail)).result if tail > 1 else u
    if kind == "expand":
        s = arith.AddIOp(arith.MulIOp(arith.RemUIOp(q, tl.cst(mid)).result, tl.cst(lanes)).result,
                         arith.DivUIOp(q, tl.cst(mid)).result).result
    else:
        s = arith.AddIOp(arith.MulIOp(arith.RemUIOp(q, tl.cst(lanes)).result, tl.cst(mid)).result,
                         arith.DivUIOp(q, tl.cst(lanes)).result).result
    if tail == 1:
        return s
    return arith.AddIOp(arith.MulIOp(s, tl.cst(tail)).result, arith.RemUIOp(u, tl.cst(tail)).result).result


def _step(perm, du):
    """The distance in the unreshaped tile of two elements `du` apart in the reshaped one, along one axis."""
    kind, lanes, mid, tail = perm
    if du < tail:
        return du
    q, r = divmod(du, tail)
    first = mid if kind == "expand" else lanes
    scale = (lanes if kind == "expand" else mid) * tail
    if r == 0 and q < first:
        return q * scale
    q2, r2 = divmod(q, first)
    if r == 0 and r2 == 0:
        return q2 * tail
    raise NotImplementedError(f"{NAME}: a vector steps {du} elements through a reshape of the lane axis {perm}")


def _build_access(store, vt, value, mem, idx, step, count, wide):
    """One access of `count` elements of `mem` at `idx`, a strided one where they are `step` apart (or longer than a row
    of `mem`, `wide`); the loaded value."""
    if vt is not None and count > 1 and (step != 1 or wide):
        if len(VectorType(vt).shape) != 1:
            raise NotImplementedError(f"{NAME}: a vector of shape {VectorType(vt).shape} along the lane axis")
        i64 = IntegerType.get_signless(64)
        attrs = {"stride": IntegerAttr.get(i64, step), "count": IntegerAttr.get(i64, count)}
        if store:
            return Operation.create("pytorchsim.strided_store", operands=[value, mem] + idx, attributes=attrs)
        return Operation.create("pytorchsim.strided_load", results=[vt], operands=[mem] + idx,
                                attributes=attrs).results[0]
    if store:
        return (memref.StoreOp if vt is None else vector.StoreOp)(value, mem, idx)
    return (memref.LoadOp(mem, idx) if vt is None else vector.LoadOp(vt, mem, idx)).result


def _slice(name, ty, ops, **ints):
    """vector.insert_strided_slice or extract_strided_slice with unit strides."""
    i64 = IntegerType.get_signless(64)
    attrs = {k: ArrayAttr.get([IntegerAttr.get(i64, v)]) for k, v in ints.items()}
    attrs["strides"] = ArrayAttr.get([IntegerAttr.get(i64, 1)])
    return Operation.create(name, results=[ty], operands=ops, attributes=attrs).results[0]


def _rewrite(op):
    """`op` indexed by its tile's row, as strided or as one access per row where its vector runs along the lane rows, and on
    the unreshaped tile where its tile is a reshape of the lane axis."""
    at, store = _ACCESS[op.name]
    mem = op.operands[at]
    if not in_scratchpad(mem.type) or is_uniform(mem):
        return
    lane = tl.lane_of(op)
    lanes = loop_bounds(lane.owner.owner)[1] if lane is not None else None
    chain = _chain(mem)
    if lane is None and chain is None:
        return
    reach, count = _span(op, store)
    shape = list(MemRefType(mem.type).shape)
    vec = lane is not None and reach > _row_size(mem)
    if (vec or chain is not None) and op.name not in _PLAIN:
        raise NotImplementedError(f"{NAME}: {op.name} moves {count} elements past one row of its tile, or through a "
                                  f"reshape of its lane axis: {op}")
    if chain is not None and lanes is not None and any(p[1] != lanes for p in chain[1]):
        raise NotImplementedError(f"{NAME}: a reshape of {[p[1] for p in chain[1]]} lanes in a loop over {lanes}: {op}")
    own = prod(shape[1:])
    if vec and own > 1 and count % own:
        raise NotImplementedError(f"{NAME}: a vector of {count} elements past rows of {own}: {op}")
    chunks = count // own if vec and own > 1 else 1
    across = chain is not None and not vec and shape and count > shape[-1] and op.name in _PLAIN
    if across:
        own = shape[-1]
        if count % own:
            raise NotImplementedError(f"{NAME}: a vector of {count} elements past rows of {own}: {op}")
        chunks = count // own
    with InsertionPoint(op), op.location:
        idx = _indices(op, mem, at + 1)
        if lane is not None:
            idx[0] = arith.AddIOp(arith.MulIOp(idx[0], tl.cst(lanes)).result, lane).result
        if chain is None and not vec and op.name not in _AFFINE:
            for k, v in enumerate(idx):
                op.operands[at + 1 + k] = v
            return
        vt = None if op.name in ("affine.load", "affine.store", "memref.load", "memref.store") else \
            (op.operands[0] if store else op.results[0]).type
        chunk = vt if chunks == 1 else VectorType.get([own], VectorType(vt).element_type)
        acc = None
        if not store and chunks > 1:
            zero = 0 if isinstance(VectorType(vt).element_type, IntegerType) else 0.0
            acc = arith.ConstantOp(vt, Attribute.parse(f"dense<{zero}> : {vt}")).result
        if across:
            flat = tl.cst(0)
            for k, i in enumerate(idx):
                flat = arith.AddIOp(flat, arith.MulIOp(i, tl.cst(prod(shape[k + 1:]))).result).result
        for j in range(chunks):
            at_j = idx if j == 0 else [arith.AddIOp(idx[0], tl.cst(j * lanes)).result] + idx[1:]
            if across:
                at_j = tl.delinear(arith.AddIOp(flat, tl.cst(j * own)).result, shape)
            n = own if chunks > 1 else count
            along = (0, lanes) if vec and chunks == 1 else (len(idx) - 1, int(n > 1))
            if chain is not None:
                target, at_j, step = _resolve(chain, at_j, *along)
            else:
                target = mem
                so = strides_and_offset(mem.type)
                step = lanes * (so[0][0] if so is not None and so[0][0] > 0 else own) if vec and chunks == 1 else 1
            wide = chain is not None and n > MemRefType(target.type).shape[-1]
            value = _slice("vector.extract_strided_slice", chunk, [op.operands[0]], offsets=j * own, sizes=own) \
                if store and chunks > 1 else (op.operands[0] if store else None)
            got = _build_access(store, chunk, value, target, at_j, step, n, wide)
            if not store and chunks > 1:
                acc = _slice("vector.insert_strided_slice", vt, [got, acc], offsets=j * own)
            elif not store:
                acc = got
    if not store:
        op.results[0].replace_all_uses_with(acc)
    op.erase()


def _copy(op):
    """A memref.copy of a view of a reshaped lane axis as one scalar load and store per element."""
    src, dst = op.operands
    chains = [_chain(m) for m in (src, dst)]
    if chains == [None, None]:
        return
    shape = list(MemRefType(src.type).shape)

    def body(ivs, _):
        sides = [(m, ivs) if c is None else _resolve(c, ivs, 0, 0)[:2] for m, c in zip((src, dst), chains)]
        memref.StoreOp(memref.LoadOp(*sides[0]).result, *sides[1])
        return []
    with InsertionPoint(op), op.location:
        tl.loops(shape, body)
    op.erase()


def _lane_view(v):
    """Is `v` a reshape of the lane axis, or a view of one?"""
    o = producer(v)
    return o is not None and o.name in _RESHAPE + ("memref.subview",) and (bool(_perm(o)) or _lane_view(o.operands[0]))


def run(module, **_):
    """Every access of a non-uniform scratchpad tile inside a lane loop at its row, lane_row * active_lanes + lane, and every
    access through a reshape of the lane axis at the unreshaped tile's offset."""
    for op in [o for o in walk(module.operation) if o.name in _ACCESS]:
        _rewrite(op)
    for op in [o for o in walk(module.operation) if o.name == "memref.copy"]:
        _copy(op)
    while True:
        dead = [o for o in walk(module.operation) if o.name in _RESHAPE + ("memref.subview",)
                and not list(o.results[0].uses) and _lane_view(o.results[0])]
        if not dead:
            break
        for o in dead:
            o.erase()
    for o in walk(module.operation):
        if _perm(o):
            raise NotImplementedError(f"{NAME}: a reshape of the lane axis is used by "
                                      f"{[u.owner.name for u in o.results[0].uses]}, not by accesses: {o}")
