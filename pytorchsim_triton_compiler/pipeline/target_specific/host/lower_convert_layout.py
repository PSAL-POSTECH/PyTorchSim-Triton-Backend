"""pytorchsim-lower-convert-layout: every pytorchsim.convert_layout as loops over the tiles, each element of the walk
(layout_convert.pairs_of's: the destination's logical shape, the window's smaller side, or the flat logical order of a
reshape) read at its logical place in the source and written at its logical place in the destination."""
from mlir.dialects import arith, memref
from mlir.ir import InsertionPoint, MemRefType

from ....support.passes import pass_name
from ....support.ir_utils import walk
from . import tiles as tl

NAME = pass_name(__name__)
CONVERT = "pytorchsim.convert_layout"

def _convert_layout(op):
    """dst = src as layout_convert.pairs_of says: each element of the walk (the destination's logical shape, the
    window's smaller side, or the flat logical order of a reshape) read at its logical place in the source and
    written at its logical place in the destination."""
    from mlir.ir import DenseI64ArrayAttr
    from ....support.indexing_maps import get_kept_axes
    src, dst, *pad = op.operands
    at = op.attributes
    sp, dp = list(DenseI64ArrayAttr(at["src_perm"])), list(DenseI64ArrayAttr(at["dst_perm"]))
    ss0, ds0 = list(MemRefType(src.type).shape), list(MemRefType(dst.type).shape)
    ss, ds = [0] * len(sp), [0] * len(dp)
    for k, a in enumerate(sp):
        ss[a] = ss0[k]
    for k, a in enumerate(dp):
        ds[a] = ds0[k]
    ints = lambda name: list(DenseI64ArrayAttr(at[name]))
    with InsertionPoint(op), op.location:
        def move(X, Y):
            memref.StoreOp(memref.LoadOp(src, [X[p] for p in sp]).result, dst, [Y[p] for p in dp])

        if "added_dims" in at:
            added = set(ints("added_dims"))
            kept = [d for d in range(len(ds)) if d not in added]
            tl.loops(ds, lambda w, _: move([w[d] for d in kept], w) or [])
        elif "static_offsets" in at:
            offs, sizes, steps = ints("static_offsets"), ints("static_sizes"), ints("static_strides")
            into = "into_window" in at
            small = ss if into else ds
            kept = get_kept_axes(sizes, small)
            if kept is None:
                raise NotImplementedError(f"{NAME}: a window that keeps no axes of its tile: {op}")

            def win(w, _):
                x = [tl.cst(o) for o in offs]
                for j, a in enumerate(kept):
                    x[a] = arith.AddIOp(x[a], arith.MulIOp(w[j], tl.cst(steps[a])).result).result
                move(w, x) if into else move(x, w)
                return []
            if pad:
                low, high = offs[dp[0]], offs[dp[0]] + (sizes[dp[0]] - 1) * steps[dp[0]] + 1
                held = lambda w: arith.OrIOp(*(arith.CmpIOp(p, w[dp[0]], tl.cst(n)).result for p, n in (
                    (arith.CmpIPredicate.ult, low), (arith.CmpIPredicate.uge, high)))).result
                def fill(w, _):
                    at = [w[p] for p in dp]
                    memref.StoreOp(arith.SelectOp(held(w), pad[0], memref.LoadOp(dst, at).result).result, dst, at)
                    return []
                tl.loops(ds, fill)
            tl.loops(small, win)
        elif ss != ds:
            total = 1
            for s in ss:
                total *= s
            tl.loops([total], lambda f, _: move(tl.delinear(f[0], ss), tl.delinear(f[0], ds)) or [])
        else:
            tl.loops(ds, lambda w, _: move(w, w) or [])
    op.erase()


MARKERS = (CONVERT,)


def run(module, **_):
    """Every pytorchsim.convert_layout as its loops."""
    for op in [o for o in walk(module.operation) if o.name == CONVERT]:
        _convert_layout(op)
