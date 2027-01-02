"""pytorchsim-lower-dot: every pytorchsim.dot as loops over its tiles, init += A x B with the products summed from zero
in f32 (i32 for an integer tile); a unit-stride output dim accumulates a row of products per k as one vector. B's rows
at and past a dot's k_bound are zeros. A pytorchsim.fused_dot is its dot, then its body on that. Its operands are f32 or
integers: host-legalize-float-types made the bf16 and 8-bit float tiles f32, so the products are exact f32 ones."""
from math import gcd

from mlir.dialects import arith, math, memref, scf, vector
from mlir.ir import (
    AffineDimExpr, AffineMap, AffineMapAttr, ArrayAttr, DenseElementsAttr, F32Type, FloatAttr, FloatType,
    InsertionPoint, IntegerAttr, IntegerType, MemRefType, Operation, VectorType)

from ....support.passes import pass_name
from ....support.ir_utils import FUSED_DOT_OP, attrs_of, build_vector_body, operand_segments, walk
from ....support.vector_loops import REDUCE_KIND, get_identity
from ....contract import host_cpu
from . import tiles as tl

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


def _bounded(v, k, bound):
    """`v` where the K index `k` is below the dot's `bound` (None: `v`), zero past it."""
    if bound is None:
        return v
    below = arith.CmpIOp(arith.CmpIPredicate.slt, k, arith.IndexCastOp(k.type, bound).result).result
    zero = arith.ConstantOp(v.type, DenseElementsAttr.get_splat(v.type, _zero(_scalar(v.type)))
                            if isinstance(v.type, VectorType) else _zero(v.type)).result
    if isinstance(v.type, VectorType):
        below = vector.BroadcastOp(VectorType.get(VectorType(v.type).shape, below.type), below).result
    return arith.SelectOp(below, v, zero).result


def _scalar(ty):
    return VectorType(ty).element_type if isinstance(ty, VectorType) else ty


def _zero(ty):
    return FloatAttr.get(ty, 0.0) if isinstance(ty, FloatType) else IntegerAttr.get(ty, 0)


def _k_bound(op):
    """The dot's k_bound, or None."""
    return op.operands[3] if len(op.operands) > 3 else None


def _dot_rows(lanes, op):
    """init += A x B over the tiles' indexing maps, f32 (i32 for an integer tile) accumulation, the products summed
    from zero and then added to init. Inputs are widened once; a unit-stride output dim accumulates `width` products per
    k as one vector."""
    a, b, p = op.operands[:3]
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
        widened = [tl.widen(tl.Tile(v), acc_ty) for v in (a, b)]
        tiles = [w[0] for w in widened] + [tl.Tile(p)]
        got = tl.vector_dim(tiles, maps, out_dims, extent, lanes)
        vdim, width = got if got else (None, None)
        ty = VectorType.get([width], acc_ty) if got else acc_ty
        init_vty = VectorType.get([width], init_ty) if got else init_ty
        steps = [extent[d] // width if d == vdim else extent[d] for d in out_dims]

        def outer(ivs, _):
            idx = [None] * n_dims
            for d, v in zip(out_dims, ivs):
                idx[d] = arith.MulIOp(v, tl.cst(width)).result if d == vdim else v

            def inner(rivs, carried):
                for d, v in zip(red, rivs):
                    idx[d] = v
                row = []
                for t, m in zip(tiles[:2], maps[:2]):
                    at = tl.map_dims(m, idx)
                    if vdim in [e.position for e in m.results]:
                        row.append(Operation.create("vector.load", results=[ty], operands=[t.value] + at).results[0])
                    else:
                        x = memref.LoadOp(t.value, at).result
                        row.append(vector.BroadcastOp(ty, x).result if got else x)
                row[1] = _bounded(row[1], idx[red[0]], _k_bound(op)) if len(red) == 1 else row[1]
                prod = (arith.MulFOp if isf else arith.MulIOp)(row[0], row[1]).result
                return [(arith.AddFOp if isf else arith.AddIOp)(carried[0], prod).result]

            zero = FloatAttr.get(acc_ty, 0.0) if isf else IntegerAttr.get(acc_ty, 0)
            if got:
                zero = DenseElementsAttr.get_splat(ty, zero)
            (total,) = tl.loops([extent[d] for d in red], inner, [arith.ConstantOp(ty, zero).result])
            at = tl.map_dims(maps[2], idx)
            if got:
                old = Operation.create("vector.load", results=[init_vty], operands=[p] + at).results[0]
            else:
                old = memref.LoadOp(p, at).result
            total = tl.cast((arith.AddFOp if isf else arith.AddIOp)(total, tl.cast(old, ty)).result, init_vty)
            if got:
                Operation.create("vector.store", results=[], operands=[total, p] + at)
            else:
                memref.StoreOp(total, p, at)
            return []
        tl.loops(steps, outer)
        for _t, buf in widened:
            if buf is not None:
                memref.DeallocOp(buf)
    op.erase()


MARKERS = (DOT, FUSED_DOT_OP)
_BODY_WIDTH = 64
"""The elements a fused dot's body takes at a time, at the most."""


def _plan(op, lanes):
    """(maps, size per dim, batch dims, m, n, k) of a dot with one row dim, one column dim and one reduction dim, else None."""
    a, b, p = op.operands[:3]
    shapes = [list(MemRefType(v.type).shape) for v in (a, b, p)]
    maps = ([AffineMapAttr(m).value for m in ArrayAttr(op.attributes["indexing_maps"])]
            if "indexing_maps" in op.attributes else _default_maps([len(x) for x in shapes]))
    runs = [e for e in maps[0].results if not isinstance(e, AffineDimExpr)]
    if any(not isinstance(e, AffineDimExpr) for m in maps[1:] for e in m.results) or len(runs) not in (0, 2):
        return None
    pos = [[e.position for e in m.results if isinstance(e, AffineDimExpr)] for m in maps]
    shapes[0] = [n for n, e in zip(shapes[0], maps[0].results) if isinstance(e, AffineDimExpr)]
    pos[0] += [runs[0].lhs.position] if runs else []
    shapes[0] += [shapes[2][pos[2].index(pos[0][-1])]] if runs else []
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


def _block(acc_ty):
    """(rows, vectors, lanes per vector) of the C block held in registers: one vector is a register of the machine's
    width; the largest rows x vectors x lanes with rows x vectors + vectors + 1 (one B slice, one broadcast) within the
    registers, at most 12 rows and 4 vectors; on a tie the fewest loads per k (rows broadcasts + vectors B loads)."""
    t = host_cpu.TARGETS[host_cpu.arch()]
    lanes = t["vector_bits"] // acc_ty.width
    _, _, rows, vectors = max((r * v, -(r + v), r, v) for r in range(1, 13) for v in range(1, 5)
                              if r * v + v + 1 <= t["registers"])
    return rows, vectors, lanes


def _dot(lanes, op):
    """init += A x B: A and B packed once into [batch][M][K] and [batch][K][N] arrays of f32 (i32), then blocks of rows by
    columns held as vector accumulators across k, one multiply-add per row per vector per k; tails are blocks of their own
    size, and a dot of another shape runs the row loop. The multiply-add of a dot whose operands are narrower than f32
    (bf16, f16, fp8: their products are exact in f32, so fusing changes no bit) is llvm.fma, fused whatever
    -fp-contract says; an f32-operand dot (24-bit, left unrounded when its accumulator is not f32) and an integer dot
    multiply and then add."""
    plan = _plan(op, lanes)
    a, b, p = op.operands[:3]
    if plan is None:
        return _dot_rows(lanes, op)
    maps, extent, batch, m_d, n_d, k_d = plan
    c_tile = tl.Tile(p)
    pos_c = [e.position for e in maps[2].results]
    if c_tile.unit(pos_c.index(n_d)):
        x_at, y_at, r_d, v_d = 0, 1, m_d, n_d
    elif c_tile.unit(pos_c.index(m_d)):
        x_at, y_at, r_d, v_d = 1, 0, n_d, m_d
    else:
        return _dot_rows(lanes, op)
    x, y = op.operands[x_at], op.operands[y_at]
    m_d, n_d = r_d, v_d
    init_ty = MemRefType(p.type).element_type
    acc_ty = _acc_type(init_ty)
    isf = isinstance(acc_ty, FloatType)
    M, N, K = extent[m_d], extent[n_d], extent[k_d]
    nb = 1
    for d in batch:
        nb *= extent[d]
    rr, nv, vl = _block(acc_ty)
    fused = isf and all(getattr(MemRefType(v.type).element_type, "width", 32) < 32 for v in (x, y))
    with InsertionPoint(op), op.location:
        def pack(v, m, dims, bound):
            buf = memref.AllocOp(MemRefType.get([nb * extent[dims[-2]] * extent[dims[-1]]], acc_ty), [], []).result

            def put(ivs, _):
                idx = [None] * len(extent)
                lin = tl.cst(0)
                for d, i in zip(batch + dims[-2:], ivs):
                    idx[d] = i
                    lin = arith.AddIOp(arith.MulIOp(lin, tl.cst(extent[d])).result, i).result
                got = tl.cast(memref.LoadOp(v, tl.map_dims(m, idx)).result, acc_ty)
                memref.StoreOp(_bounded(got, idx[k_d], bound), buf, [lin])
                return []
            tl.loops([extent[d] for d in batch + dims[-2:]], put)
            return buf
        a_buf = pack(x, maps[x_at], [m_d, k_d], _k_bound(op) if x_at == 1 else None)
        b_buf = pack(y, maps[y_at], [k_d, n_d], _k_bound(op) if y_at == 1 else None)
        zero = FloatAttr.get(acc_ty, 0.0) if isf else IntegerAttr.get(acc_ty, 0)

        def block(bi, m0, r, n0, w):
            """The r x w block of C at row m0, column n0 of batch bi, as vectors of at most vl lanes."""
            offs = [(o, min(vl, w - o)) for o in range(0, w, vl)]
            vts = [VectorType.get([n], acc_ty) for _, n in offs]
            accs = [arith.ConstantOp(vt, DenseElementsAttr.get_splat(vt, zero)).result for _ in range(r) for vt in vts]
            loop = scf.ForOp(tl.cst(0), tl.cst(K), tl.cst(1), accs)
            with InsertionPoint(loop.body):
                k = loop.induction_variable
                row = arith.AddIOp(arith.MulIOp(bi, tl.cst(K)).result, k).result
                base = arith.AddIOp(arith.MulIOp(row, tl.cst(N)).result, n0).result
                bvs = [Operation.create("vector.load", results=[vt], operands=[
                    b_buf, arith.AddIOp(base, tl.cst(o)).result]).results[0] for (o, _), vt in zip(offs, vts)]
                out = []
                for i in range(r):
                    arow = arith.AddIOp(arith.MulIOp(bi, tl.cst(M)).result, arith.AddIOp(m0, tl.cst(i)).result).result
                    x = memref.LoadOp(a_buf, [arith.AddIOp(arith.MulIOp(arow, tl.cst(K)).result, k).result]).result
                    for j, vt in enumerate(vts):
                        xv = vector.BroadcastOp(vt, x).result
                        acc = loop.inner_iter_args[i * len(vts) + j]
                        if fused:
                            out.append(math.FmaOp(xv, bvs[j], acc).result)
                        else:
                            prod = (arith.MulFOp if isf else arith.MulIOp)(xv, bvs[j]).result
                            out.append((arith.AddFOp if isf else arith.AddIOp)(acc, prod).result)
                scf.YieldOp(out)
            for i in range(r):
                idx = [None] * len(extent)
                idx[m_d] = arith.AddIOp(m0, tl.cst(i)).result
                for d, bd in zip(batch, _basis(bi, [extent[d] for d in batch])):
                    idx[d] = bd
                for j, ((o, n), vt) in enumerate(zip(offs, vts)):
                    idx[n_d] = arith.AddIOp(n0, tl.cst(o)).result
                    at = tl.map_dims(maps[2], idx)
                    init_vt = VectorType.get([n], init_ty)
                    old = Operation.create("vector.load", results=[init_vt], operands=[p] + at).results[0]
                    new = (arith.AddFOp if isf else arith.AddIOp)(loop.results[i * len(vts) + j], tl.cast(old, vt)).result
                    Operation.create("vector.store", results=[], operands=[tl.cast(new, init_vt), p] + at)

        def over(count, step, body):
            """`body(start, size)` for each full block of `step` of `count`, then once for the tail."""
            main = count // step * step
            if main:
                loop = scf.ForOp(tl.cst(0), tl.cst(main), tl.cst(step))
                with InsertionPoint(loop.body):
                    body(loop.induction_variable, step)
                    scf.YieldOp([])
            if count - main:
                body(tl.cst(main), count - main)

        def per_batch(bi):
            over(M, rr, lambda m0, r: over(N, nv * vl, lambda n0, w: block(bi, m0, r, n0, w)))
        if nb == 1:
            per_batch(tl.cst(0))
        else:
            loop = scf.ForOp(tl.cst(0), tl.cst(nb), tl.cst(1))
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
        out.append(arith.RemUIOp(arith.DivUIOp(i, tl.cst(stride)).result, tl.cst(s)).result)
        stride *= s
    return list(reversed(out))


def _split_fused_dot(op):
    """`op` as a pytorchsim.dot and a loop over each lane's row of its product that computes the body in vectors, the
    reductions carried along the row."""
    _, _, _, n_out, n_in, _ = operand_segments(op)
    operands = list(op.operands)
    product, outs, ins = operands[2], operands[3:3 + n_out], operands[3 + n_out:3 + n_out + n_in]
    block = op.regions[0].blocks[0]
    args, results = list(block.arguments), list([o.operation for o in block.operations][-1].operands)
    maps = [AffineMapAttr(m).value for m in ArrayAttr(op.attributes["consumer_maps"])]
    taken = dict(zip(args, [(product, AffineMap.get_identity(2)), *zip(ins, maps[n_out:])]))
    folds = [k for k in range(n_out) if maps[k] != AffineMap.get_identity(2)]
    rows, columns = MemRefType(product.type).shape
    width = gcd(columns, _BODY_WIDTH)

    def at(m, row, column):
        return [[row, column][e.position] if isinstance(e, AffineDimExpr) else tl.cst(0) for e in m.results]

    def build_row(ivs, _):
        def build_vectors(rivs, accs):
            column = arith.MulIOp(rivs[0], tl.cst(width)).result

            def value(v):
                ty = VectorType.get([width], v.type)
                if v in taken:
                    mem, m = taken[v]
                    index = at(m, ivs[0], column)
                    if any(isinstance(e, AffineDimExpr) and e.position == 1 for e in m.results):
                        return Operation.create("vector.load", results=[ty], operands=[mem, *index]).results[0]
                    return vector.BroadcastOp(ty, memref.LoadOp(mem, index).result).result
                if v == args[-2]:
                    return vector.BroadcastOp(ty, ivs[0]).result
                if v == args[-1]:
                    return arith.AddIOp(vector.BroadcastOp(ty, column).result, vector.StepOp(ty).result).result
                return None
            env = {args[1 + n_in + k]: acc for k, acc in zip(folds, accs)}
            made = build_vector_body(block.operations, width, env, provide=value, loc=op.location)
            for k in range(n_out):
                if k not in folds:
                    Operation.create("vector.store", operands=[made[k], outs[k], *at(maps[k], ivs[0], column)])
            return [made[k] for k in folds]
        kinds = [results[k].owner.operation.name for k in folds]
        types = [VectorType.get([width], results[k].type) for k in folds]
        accs = tl.loops([columns // width], build_vectors, [
            arith.ConstantOp(t, DenseElementsAttr.get_splat(t, get_identity(c, t.element_type))).result
            for c, t in zip(kinds, types)])
        for k, c, acc in zip(folds, kinds, accs):
            got = vector.ReductionOp(results[k].type, vector.CombiningKind[REDUCE_KIND[c]], acc).result
            memref.StoreOp(got, outs[k], at(maps[k], ivs[0], None))
        return []
    with InsertionPoint(op), op.location:
        Operation.create(DOT, operands=operands[:3] + operands[3 + n_out + n_in:], attributes={
            k: v for k, v in attrs_of(op).items() if k not in ("consumer_maps", "operandSegmentSizes")})
        tl.loops([rows], build_row)
    op.erase()


def run(module, vectorlane=None, **_):
    """Every pytorchsim.dot, a fused one's too, as its loops."""
    for op in [o for o in walk(module.operation) if o.name == FUSED_DOT_OP]:
        _split_fused_dot(op)
    for op in [o for o in walk(module.operation) if o.name == DOT]:
        _dot(vectorlane, op)
