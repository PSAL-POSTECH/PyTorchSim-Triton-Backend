"""convert-semantic-ops: the whole-tile ops restore_alternatives puts back (pytorchsim_host.*), as loops over the
tiles' banks: a scratchpad tile is lane-banked (row i0 of a tile in lane i0 % lanes, trip i0 // lanes), so a
cross-lane op reads and writes it element by element, outside the loops over the lanes."""
from mlir.dialects import arith, memref, scf, vector
from mlir.ir import (
    AffineDimExpr, AffineMapAttr, ArrayAttr, Attribute, DenseElementsAttr, FloatAttr, FloatType, IndexType, InsertionPoint, IntegerAttr,
    IntegerType, MemRefType, Operation, UnitAttr, VectorType)

from ...passes import pass_name
from ...passes.utils.ir_utils import strides_and_offset, walk
from . import spad
from .lane_loops import HOST

NAME = pass_name(__name__)
DOT = "pytorchsim_host.dot"
REDUCTION, CONVERT, GATHER = ("pytorchsim_host.reduction", "pytorchsim_host.convert_layout", "pytorchsim_host.gather")


def _layout(mem):
    """(strides, offset) of the tile `mem` as index values: the type's when it states them, else what the view's
    descriptor holds (a view at a loop's offset)."""
    from mlir.ir import Operation, ShapedType
    dyn = ShapedType.get_dynamic_stride_or_offset()
    while True:
        d = getattr(getattr(mem, "owner", None), "operation", getattr(mem, "owner", None))
        so = strides_and_offset(mem.type)
        if (so is not None and dyn not in so[0] and so[1] != dyn) or getattr(d, "name", None) != "memref.cast":
            break
        mem = d.operands[0]
    mt = MemRefType(mem.type)
    if so is not None and dyn not in so[0] and so[1] != dyn:
        return [spad.cst(s) for s in so[0]], spad.cst(so[1])
    rank = mt.rank
    idx = IndexType.get()
    base = MemRefType.get([], mt.element_type, None, mt.memory_space)
    got = Operation.create("memref.extract_strided_metadata", results=[base, idx] + [idx] * (2 * rank),
                           operands=[mem]).results
    return list(got)[2 + rank:], got[1]


def _at(module, lanes, mem, idx, lane=None):
    """(flat global, index in it) of element `idx` (index values) of scratchpad tile `mem`, a whole-tile read of the
    lane and bank the element is in."""
    flat, bank, elem = spad.flat_ref(module, spad.root_global(mem), lanes)
    shape = list(MemRefType(mem.type).shape)
    strides, off = _layout(mem)
    if shape and shape[0] > 1:
        lane = arith.RemUIOp(idx[0], spad.cst(lanes)).result
        trip = arith.DivUIOp(idx[0], spad.cst(lanes)).result
    else:
        lane, trip = (spad.cst(0) if lane is None else lane), spad.cst(0)
    at = arith.AddIOp(off, arith.MulIOp(trip, strides[0] if strides else spad.cst(0)).result).result
    for i, s in zip(idx[1:], strides[1:]):
        at = arith.AddIOp(at, arith.MulIOp(i, s).result).result
    return flat, arith.AddIOp(arith.MulIOp(lane, spad.cst(bank)).result, at).result, elem


def _map_dims(m, idx):
    """The index values of a result of an indexing map over the loop variables `idx`."""
    out = []
    for e in m.results:
        if isinstance(e, AffineDimExpr):
            out.append(idx[e.position])
        else:
            raise NotImplementedError(f"{NAME}: an indexing map result that is no loop variable: {m}")
    return out


def _loops(extents, body, inits=()):
    """`body(ivs, carried) -> carried` in one scf.for per extent, outermost first, the values carried by the
    innermost; the loops' results."""
    def rec(k, ivs, carried):
        if k == len(extents):
            return body(ivs, carried)
        loop = scf.ForOp(spad.cst(0), spad.cst(extents[k]), spad.cst(1), list(carried))
        with InsertionPoint(loop.body):
            out = rec(k + 1, ivs + [loop.induction_variable], list(loop.inner_iter_args))
            scf.YieldOp(list(out))
        return list(loop.results)
    return rec(0, [], list(inits))


class _Tile:
    """A dot operand: where element `idx` of it sits (a global and an offset), and whether a step along its axis
    `pos` moves by one element. A scratchpad tile is lane-banked (axis 0 splits over the lanes); a widened copy is plain."""

    def __init__(self, module, lanes, value, flat=None):
        self.module, self.lanes, self.value, self.flat = module, lanes, value, flat
        self.shape = list(MemRefType(value.type).shape)

    def addr(self, idx):
        if self.flat is None:
            flat, at, _ = _at(self.module, self.lanes, self.value, idx)
            return flat, at
        at = idx[0]
        for i, n in zip(idx[1:], self.shape[1:]):
            at = arith.AddIOp(arith.MulIOp(at, spad.cst(n)).result, i).result
        return self.flat, at

    def unit(self, pos):
        if self.flat is not None:
            return pos == len(self.shape) - 1
        so = strides_and_offset(self.value.type)
        return pos >= 1 and so is not None and so[0][pos] == 1


def _widen(module, lanes, tile, acc_ty):
    """`tile` as a plain row-major buffer of `acc_ty`, filled once for the whole dot; (that tile, the buffer to free)."""
    elem = MemRefType(tile.value.type).element_type
    if str(elem) == str(acc_ty):
        return tile, None
    numel = 1
    for n in tile.shape:
        numel *= n
    buf = memref.AllocOp(MemRefType.get([numel], acc_ty), [], []).result
    out = _Tile(module, lanes, tile.value, buf)

    def copy(ivs, _):
        flat, at = tile.addr(ivs)
        x = memref.LoadOp(flat, [at]).result
        if isinstance(acc_ty, FloatType) and isinstance(elem, IntegerType):
            x = arith.SIToFPOp(acc_ty, x).result
        else:
            x = (arith.ExtFOp if isinstance(acc_ty, FloatType) else arith.ExtSIOp)(acc_ty, x).result
        f2, a2 = out.addr(ivs)
        memref.StoreOp(x, f2, [a2])
        return []
    _loops(tile.shape, copy)
    return out, buf


def _vector_dim(tiles, maps, out_dims, extent, lanes):
    """(the output dim the dot runs `width` elements at a time along, width), or None: the innermost output dim that is
    unit-stride in every tile having it and whose extent is a multiple of the width (the lanes, or the extent if less)."""
    for d in reversed(out_dims):
        width = min(lanes, extent[d])
        poss = [[e.position for e in m.results] for m in maps]
        if extent[d] % width == 0 and all(d not in r or t.unit(r.index(d)) for t, r in zip(tiles, poss)):
            return d, width
    return None


def _dot(module, lanes, op):
    """P = A x B over the tiles' indexing maps, f32 (i32 for an integer tile) accumulation, written to the whole of P.
    Inputs are widened once; a unit-stride output dim accumulates `width` products per k as one vector. Only these
    float multiply-adds carry `contract` (fma)."""
    a, b, p = op.operands
    maps = [AffineMapAttr(m).value for m in ArrayAttr(op.attributes["indexing_maps"])]
    n_dims = maps[0].n_dims
    shapes = [list(MemRefType(v.type).shape) for v in (a, b, p)]
    extent = [None] * n_dims
    for m, shape in zip(maps, shapes):
        for e, size in zip(m.results, shape):
            d = e.position
            extent[d] = size if extent[d] is None else min(extent[d], size)
    out_dims = [e.position for e in maps[2].results]
    red = [d for d in range(n_dims) if d not in out_dims]
    acc_ty = MemRefType(p.type).element_type
    isf = isinstance(acc_ty, FloatType)
    with InsertionPoint(op), op.location:
        widened = [_widen(module, lanes, _Tile(module, lanes, v), acc_ty) for v in (a, b)]
        tiles = [w[0] for w in widened] + [_Tile(module, lanes, p)]
        got = _vector_dim(tiles, maps, out_dims, extent, lanes)
        vdim, width = got if got else (None, None)
        ty = VectorType.get([width], acc_ty) if got else acc_ty
        steps = [extent[d] // width if d == vdim else extent[d] for d in out_dims]

        contract = Attribute.parse("#arith.fastmath<contract>")

        def tag(x):
            if got:
                (x.owner if hasattr(x, "owner") else x).operation.attributes[HOST] = UnitAttr.get()
            return x

        def outer(ivs, _):
            idx = [None] * n_dims
            for d, v in zip(out_dims, ivs):
                idx[d] = arith.MulIOp(v, spad.cst(width)).result if d == vdim else v

            def inner(rivs, carried):
                for d, v in zip(red, rivs):
                    idx[d] = v
                row = []
                for t, m in zip(tiles[:2], maps[:2]):
                    flat, at = t.addr(_map_dims(m, idx))
                    if vdim in [e.position for e in m.results]:
                        row.append(tag(Operation.create("vector.load", results=[ty], operands=[flat, at]).results[0]))
                    else:
                        x = memref.LoadOp(flat, [at]).result
                        row.append(tag(vector.BroadcastOp(ty, x).result) if got else x)
                kw = {"fastmath": contract} if isf else {}
                prod = tag((arith.MulFOp if isf else arith.MulIOp)(row[0], row[1], **kw).result)
                return [tag((arith.AddFOp if isf else arith.AddIOp)(carried[0], prod, **kw).result)]

            zero = FloatAttr.get(acc_ty, 0.0) if isf else IntegerAttr.get(acc_ty, 0)
            if got:
                zero = DenseElementsAttr.get_splat(ty, zero)
            (total,) = _loops([extent[d] for d in red], inner, [tag(arith.ConstantOp(ty, zero).result)])
            flat, at = tiles[2].addr(_map_dims(maps[2], idx))
            if got:
                tag(Operation.create("vector.store", results=[], operands=[total, flat, at]))
            else:
                memref.StoreOp(total, flat, [at])
            return []
        _loops(steps, outer)
        for _t, buf in widened:
            if buf is not None:
                memref.DeallocOp(buf)
    op.erase()


def run(module, vectorlane=None, **_):
    """Every pytorchsim_host op as its loops."""
    for op in [o for o in walk(module.operation) if o.name == DOT]:
        _dot(module, vectorlane, op)
    for name, fn in ((REDUCTION, _reduction), (CONVERT, _convert_layout), (GATHER, _gather)):
        for op in [o for o in walk(module.operation) if o.name == name]:
            fn(module, vectorlane, op)


def _delinear(c, sizes):
    """The row-major digits of `c` over `sizes` (index values)."""
    out, rest = [], c
    for k, s in enumerate(sizes):
        stride = 1
        for t in sizes[k + 1:]:
            stride *= t
        out.append(arith.RemUIOp(arith.DivUIOp(c, spad.cst(stride)).result, spad.cst(s)).result if k else
                   arith.DivUIOp(c, spad.cst(stride)).result)
    return out


def _by(name, a, b):
    from mlir.ir import Operation
    return Operation.create(name, results=[a.type], operands=[a, b]).results[0]


def _reduction(module, lanes, op):
    """dst (a row every lane holds) = by(dst, the fold of src's rows by `by`), column by column, the fold in row
    order; the answer is written to every lane's copy of dst."""
    from mlir.ir import StringAttr
    src, dst = op.operands
    by = StringAttr(op.attributes["by"]).value
    ss, ds = list(MemRefType(src.type).shape), list(MemRefType(dst.type).shape)
    rows, srest, drest = ss[0], ss[1:], ds[1:]
    total = 1
    for s in srest:
        total *= s
    with InsertionPoint(op), op.location:
        def column(ivs, _):
            c = ivs[0]
            sidx, didx = _delinear(c, srest), _delinear(c, drest)
            f, at, _e = _at(module, lanes, src, [spad.cst(0)] + sidx)
            first = memref.LoadOp(f, [at]).result

            def fold(rivs, carried):
                f2, at2, _ = _at(module, lanes, src, [arith.AddIOp(rivs[0], spad.cst(1)).result] + sidx)
                return [_by(by, carried[0], memref.LoadOp(f2, [at2]).result)]
            (folded,) = _loops([rows - 1], fold, [first]) if rows > 1 else [first]
            f3, at3, _ = _at(module, lanes, dst, [spad.cst(0)] + didx)
            new = _by(by, memref.LoadOp(f3, [at3]).result, folded)

            def put(lv, _):
                f4, at4, _ = _at(module, lanes, dst, [spad.cst(0)] + didx, lane=lv[0])
                memref.StoreOp(new, f4, [at4])
                return []
            _loops([lanes], put)
            return []
        _loops([total], column)
    op.erase()


def _convert_layout(module, lanes, op):
    """dst = src as layout_convert.pairs_of says: each element of the walk (the destination's logical shape, the
    window's smaller side, or the flat logical order of a reshape) read at its logical place in the source and
    written at its logical place in the destination; a uniform destination is written in every lane."""
    from mlir.ir import DenseI64ArrayAttr
    from ...passes.utils.bank_layout import is_uniform
    from ...passes.utils.indexing_maps import get_kept_axes
    src, dst = op.operands
    at = op.attributes
    sp, dp = list(DenseI64ArrayAttr(at["src_perm"])), list(DenseI64ArrayAttr(at["dst_perm"]))
    ss0, ds0 = list(MemRefType(src.type).shape), list(MemRefType(dst.type).shape)
    ss, ds = [0] * len(sp), [0] * len(dp)
    for k, a in enumerate(sp):
        ss[a] = ss0[k]
    for k, a in enumerate(dp):
        ds[a] = ds0[k]
    every_lane = is_uniform(dst)
    ints = lambda name: list(DenseI64ArrayAttr(at[name]))
    with InsertionPoint(op), op.location:
        def move(X, Y):
            f, a1, _e = _at(module, lanes, src, [X[p] for p in sp])
            v = memref.LoadOp(f, [a1]).result

            def put(lane):
                f2, a2, _ = _at(module, lanes, dst, [Y[p] for p in dp], lane=lane)
                memref.StoreOp(v, f2, [a2])
            if every_lane:
                _loops([lanes], lambda lv, _: put(lv[0]) or [])
            else:
                put(None)

        if "added_dims" in at:
            added = set(ints("added_dims"))
            kept = [d for d in range(len(ds)) if d not in added]
            _loops(ds, lambda w, _: move([w[d] for d in kept], w) or [])
        elif "static_offsets" in at:
            offs, sizes, steps = ints("static_offsets"), ints("static_sizes"), ints("static_strides")
            into = "into_window" in at
            small = ss if into else ds
            kept = get_kept_axes(sizes, small)
            if kept is None:
                raise NotImplementedError(f"{NAME}: a window that keeps no axes of its tile: {op}")

            def win(w, _):
                x = [spad.cst(o) for o in offs]
                for j, a in enumerate(kept):
                    x[a] = arith.AddIOp(x[a], arith.MulIOp(w[j], spad.cst(steps[a])).result).result
                move(w, x) if into else move(x, w)
                return []
            _loops(small, win)
        elif ss != ds:
            total = 1
            for s in ss:
                total *= s
            _loops([total], lambda f, _: move(_delinear(f[0], ss), _delinear(f[0], ds)) or [])
        else:
            _loops(ds, lambda w, _: move(w, w) or [])
    op.erase()


def _gather(module, lanes, op):
    """dst[i] = src[i with its `axis` coordinate replaced by index[i]], for each src and dst pair."""
    from mlir.ir import IntegerAttr
    axis = IntegerAttr(op.attributes["axis"]).value
    index, rest = op.operands[0], list(op.operands)[1:]
    shape = list(MemRefType(rest[1].type).shape)
    with InsertionPoint(op), op.location:
        def one(ivs, _):
            f, at, _e = _at(module, lanes, index, ivs)
            i = memref.LoadOp(f, [at]).result
            i = arith.IndexCastOp(IndexType.get(), i).result if not isinstance(i.type, IndexType) else i
            src_idx = [i if k == axis else v for k, v in enumerate(ivs)]
            for s, d in zip(rest[0::2], rest[1::2]):
                f1, a1, _ = _at(module, lanes, s, src_idx)
                v = memref.LoadOp(f1, [a1]).result
                f2, a2, _ = _at(module, lanes, d, ivs)
                memref.StoreOp(v, f2, [a2])
            return []
        _loops(shape, one)
    op.erase()
