"""pytorchsim-lower-dot: every pytorchsim.dot as loops over the host's memory, init += A x B with the products summed from zero
in f32 (i32 for an integer tile); a unit-stride output dim accumulates a row of products per k as one vector."""
from mlir.dialects import arith, memref, scf, vector
from mlir.ir import (
    AffineDimExpr, AffineMapAttr, ArrayAttr, DenseElementsAttr, F32Type, FloatAttr, FloatType, InsertionPoint,
    IntegerAttr, IntegerType, MemRefType, Operation, VectorType)

from ....support.passes import pass_name
from ....support.ir_utils import walk
from ....contract import host_cpu
from . import spad, tiles as tl

NAME = pass_name(__name__)
DOT = "pytorchsim.dot"

def _default_maps(ranks):
    """linalg.matmul's maps over [..batch, M, K] x [..batch, K, N] -> [..batch, M, N], as a dot with no maps states."""
    from mlir.ir import AffineMap
    batch = ranks[2] - 2
    n = batch + 3
    d = [AffineDimExpr.get(k) for k in range(n)]
    m, k, nn = d[batch], d[batch + 1], d[batch + 2]
    return [AffineMap.get(n, 0, d[:batch] + [m, k]), AffineMap.get(n, 0, d[:batch] + [k, nn]),
            AffineMap.get(n, 0, d[:batch] + [m, nn])]


def _acc_type(elem):
    """What a dot accumulates in: f32 for a float tile, i32 for an integer one."""
    return IntegerType.get_signless(32) if isinstance(elem, IntegerType) else F32Type.get()


def _dot_rows(module, lanes, op):
    """init += A x B over the tiles' indexing maps, f32 (i32 for an integer tile) accumulation, the products summed
    from zero and then added to init. Inputs are widened once; a unit-stride output dim accumulates `width` products per
    k as one vector."""
    a, b, p = op.operands
    shapes = [list(MemRefType(v.type).shape) for v in (a, b, p)]
    maps = ([AffineMapAttr(m).value for m in ArrayAttr(op.attributes["indexing_maps"])]
            if "indexing_maps" in op.attributes else _default_maps([len(x) for x in shapes]))
    n_dims = maps[0].n_dims
    extent = [None] * n_dims
    for m, shape in zip(maps, shapes):
        for e, size in zip(m.results, shape):
            d = e.position
            extent[d] = size if extent[d] is None else min(extent[d], size)
    out_dims = [e.position for e in maps[2].results]
    red = [d for d in range(n_dims) if d not in out_dims]
    init_ty = MemRefType(p.type).element_type
    acc_ty = _acc_type(init_ty)
    isf = isinstance(acc_ty, FloatType)
    with InsertionPoint(op), op.location:
        widened = [tl.widen(module, lanes, tl.Tile(module, lanes, v), acc_ty) for v in (a, b)]
        tiles = [w[0] for w in widened] + [tl.Tile(module, lanes, p)]
        got = tl.vector_dim(tiles, maps, out_dims, extent, lanes)
        vdim, width = got if got else (None, None)
        ty = VectorType.get([width], acc_ty) if got else acc_ty
        init_vty = VectorType.get([width], init_ty) if got else init_ty
        steps = [extent[d] // width if d == vdim else extent[d] for d in out_dims]

        def outer(ivs, _):
            idx = [None] * n_dims
            for d, v in zip(out_dims, ivs):
                idx[d] = arith.MulIOp(v, spad.cst(width)).result if d == vdim else v

            def inner(rivs, carried):
                for d, v in zip(red, rivs):
                    idx[d] = v
                row = []
                for t, m in zip(tiles[:2], maps[:2]):
                    flat, at = t.addr(tl.map_dims(m, idx))
                    if vdim in [e.position for e in m.results]:
                        row.append(Operation.create("vector.load", results=[ty], operands=[flat, at]).results[0])
                    else:
                        x = memref.LoadOp(flat, [at]).result
                        row.append(vector.BroadcastOp(ty, x).result if got else x)
                prod = (arith.MulFOp if isf else arith.MulIOp)(row[0], row[1]).result
                return [(arith.AddFOp if isf else arith.AddIOp)(carried[0], prod).result]

            zero = FloatAttr.get(acc_ty, 0.0) if isf else IntegerAttr.get(acc_ty, 0)
            if got:
                zero = DenseElementsAttr.get_splat(ty, zero)
            (total,) = tl.loops([extent[d] for d in red], inner, [arith.ConstantOp(ty, zero).result])
            flat, at = tiles[2].addr(tl.map_dims(maps[2], idx))
            if got:
                old = Operation.create("vector.load", results=[init_vty], operands=[flat, at]).results[0]
            else:
                old = memref.LoadOp(flat, [at]).result
            total = tl.cast((arith.AddFOp if isf else arith.AddIOp)(total, tl.cast(old, ty)).result, init_vty)
            if got:
                Operation.create("vector.store", results=[], operands=[total, flat, at])
            else:
                memref.StoreOp(total, flat, [at])
            return []
        tl.loops(steps, outer)
        for _t, buf in widened:
            if buf is not None:
                memref.DeallocOp(buf)
    op.erase()


MARKERS = (DOT,)


def _plan(op, lanes):
    """(maps, size per dim, batch dims, m, n, k) of a dot with one row dim, one column dim and one reduction dim, else None."""
    a, b, p = op.operands
    shapes = [list(MemRefType(v.type).shape) for v in (a, b, p)]
    maps = ([AffineMapAttr(m).value for m in ArrayAttr(op.attributes["indexing_maps"])]
            if "indexing_maps" in op.attributes else _default_maps([len(x) for x in shapes]))
    if any(not isinstance(e, AffineDimExpr) for m in maps for e in m.results):
        return None
    pos = [[e.position for e in m.results] for m in maps]
    extent = [None] * maps[0].n_dims
    for ps, shape in zip(pos, shapes):
        for d, size in zip(ps, shape):
            extent[d] = size if extent[d] is None else min(extent[d], size)
    a_d, b_d, c_d = (set(x) for x in pos)
    rows, cols = [d for d in pos[2] if d in a_d and d not in b_d], [d for d in pos[2] if d in b_d and d not in a_d]
    red = [d for d in range(len(extent)) if d not in c_d]
    batch = [d for d in pos[2] if d in a_d and d in b_d]
    if len(rows) != 1 or len(cols) != 1 or len(red) != 1 or len(a_d) != len(pos[0]) or len(b_d) != len(pos[1]):
        return None
    return maps, extent, batch, rows[0], cols[0], red[0]


def _dot(module, lanes, op):
    """init += A x B: A and B packed once into [batch][M][K] and [batch][K][N] arrays of f32 (i32), then blocks of rows by
    16 columns held as vector accumulators across k, one fused multiply-add per row per k; tails are blocks of their own
    size, and a dot of another shape runs the row loop."""
    plan = _plan(op, lanes)
    a, b, p = op.operands
    if plan is None:
        return _dot_rows(module, lanes, op)
    maps, extent, batch, m_d, n_d, k_d = plan
    c_tile = tl.Tile(module, lanes, p)
    pos_c = [e.position for e in maps[2].results]
    if c_tile.unit(pos_c.index(n_d)):
        x_at, y_at, r_d, v_d = 0, 1, m_d, n_d
    elif c_tile.unit(pos_c.index(m_d)):
        x_at, y_at, r_d, v_d = 1, 0, n_d, m_d
    else:
        return _dot_rows(module, lanes, op)
    x, y = op.operands[x_at], op.operands[y_at]
    m_d, n_d = r_d, v_d
    init_ty = MemRefType(p.type).element_type
    acc_ty = _acc_type(init_ty)
    isf = isinstance(acc_ty, FloatType)
    M, N, K = extent[m_d], extent[n_d], extent[k_d]
    nb = 1
    for d in batch:
        nb *= extent[d]
    rr = 4 if host_cpu.TARGETS[host_cpu.arch()]["registers"] <= 16 else 8
    with InsertionPoint(op), op.location:
        def pack(v, m, dims):
            tile = tl.Tile(module, lanes, v)
            buf = memref.AllocOp(MemRefType.get([nb * extent[dims[-2]] * extent[dims[-1]]], acc_ty), [], []).result

            def put(ivs, _):
                idx = [None] * len(extent)
                lin = spad.cst(0)
                for d, i in zip(batch + dims[-2:], ivs):
                    idx[d] = i
                    lin = arith.AddIOp(arith.MulIOp(lin, spad.cst(extent[d])).result, i).result
                f, at = tile.addr(tl.map_dims(m, idx))
                memref.StoreOp(tl.cast(memref.LoadOp(f, [at]).result, acc_ty), buf, [lin])
                return []
            tl.loops([extent[d] for d in batch + dims[-2:]], put)
            return buf
        a_buf, b_buf = pack(x, maps[x_at], [m_d, k_d]), pack(y, maps[y_at], [k_d, n_d])
        zero = FloatAttr.get(acc_ty, 0.0) if isf else IntegerAttr.get(acc_ty, 0)

        def block(bi, m0, r, n0, w):
            """The r x w block of C at row m0, column n0 of batch bi."""
            vt = VectorType.get([w], acc_ty)
            accs = [arith.ConstantOp(vt, DenseElementsAttr.get_splat(vt, zero)).result for _ in range(r)]
            loop = scf.ForOp(spad.cst(0), spad.cst(K), spad.cst(1), accs)
            with InsertionPoint(loop.body):
                k = loop.induction_variable
                row = arith.AddIOp(arith.MulIOp(bi, spad.cst(K)).result, k).result
                bv = Operation.create("vector.load", results=[vt], operands=[
                    b_buf, arith.AddIOp(arith.MulIOp(row, spad.cst(N)).result, n0).result]).results[0]
                out = []
                for i in range(r):
                    arow = arith.AddIOp(arith.MulIOp(bi, spad.cst(M)).result, arith.AddIOp(m0, spad.cst(i)).result).result
                    x = memref.LoadOp(a_buf, [arith.AddIOp(arith.MulIOp(arow, spad.cst(K)).result, k).result]).result
                    xv = vector.BroadcastOp(vt, x).result
                    acc = loop.inner_iter_args[i]
                    out.append(vector.FMAOp(xv, bv, acc).result if isf else
                               arith.AddIOp(acc, arith.MulIOp(xv, bv).result).result)
                scf.YieldOp(out)
            init_vt = VectorType.get([w], init_ty)
            for i in range(r):
                idx = [None] * len(extent)
                idx[m_d], idx[n_d] = arith.AddIOp(m0, spad.cst(i)).result, n0
                for d, bd in zip(batch, _basis(bi, [extent[d] for d in batch])):
                    idx[d] = bd
                f, at = c_tile.addr(tl.map_dims(maps[2], idx))
                old = Operation.create("vector.load", results=[init_vt], operands=[f, at]).results[0]
                new = (arith.AddFOp if isf else arith.AddIOp)(loop.results[i], tl.cast(old, vt)).result
                Operation.create("vector.store", results=[], operands=[tl.cast(new, init_vt), f, at])

        def over(count, step, body):
            """`body(start, size)` for each full block of `step` of `count`, then once for the tail."""
            main = count // step * step
            if main:
                loop = scf.ForOp(spad.cst(0), spad.cst(main), spad.cst(step))
                with InsertionPoint(loop.body):
                    body(loop.induction_variable, step)
                    scf.YieldOp([])
            if count - main:
                body(spad.cst(main), count - main)

        def per_batch(bi):
            over(M, rr, lambda m0, r: over(N, 16, lambda n0, w: block(bi, m0, r, n0, w)))
        if nb == 1:
            per_batch(spad.cst(0))
        else:
            loop = scf.ForOp(spad.cst(0), spad.cst(nb), spad.cst(1))
            with InsertionPoint(loop.body):
                per_batch(loop.induction_variable)
                scf.YieldOp([])
        memref.DeallocOp(a_buf)
        memref.DeallocOp(b_buf)
    op.erase()


def _basis(i, sizes):
    """The row-major digits of the linear batch index `i` over `sizes`."""
    out, stride = [], 1
    for s in reversed(sizes):
        out.append(arith.RemUIOp(arith.DivUIOp(i, spad.cst(stride)).result, spad.cst(s)).result)
        stride *= s
    return list(reversed(out))


def run(module, vectorlane=None, **_):
    """Every pytorchsim.dot as its loops."""
    for op in [o for o in walk(module.operation) if o.name == DOT]:
        _dot(module, vectorlane, op)
