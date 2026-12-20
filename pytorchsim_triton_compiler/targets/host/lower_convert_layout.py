"""pytorchsim-lower-convert-layout: every pytorchsim.convert_layout as loops over the tiles' banks, each element of the walk
(layout_convert.pairs_of's: the destination's logical shape, the window's smaller side, or the flat logical order of a
reshape) read at its logical place in the source and written at its logical place in the destination."""
from mlir.dialects import arith, memref
from mlir.ir import InsertionPoint, MemRefType

from ...passes import pass_name
from ...passes.utils.ir_utils import walk
from . import spad, tiles as tl

NAME = pass_name(__name__)
CONVERT = "pytorchsim.convert_layout"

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
            f, a1, _e = tl.locate(module, lanes, src, [X[p] for p in sp])
            v = memref.LoadOp(f, [a1]).result

            def put(lane):
                f2, a2, _ = tl.locate(module, lanes, dst, [Y[p] for p in dp], lane=lane)
                memref.StoreOp(v, f2, [a2])
            if every_lane:
                tl.loops([lanes], lambda lv, _: put(lv[0]) or [])
            else:
                put(None)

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
                x = [spad.cst(o) for o in offs]
                for j, a in enumerate(kept):
                    x[a] = arith.AddIOp(x[a], arith.MulIOp(w[j], spad.cst(steps[a])).result).result
                move(w, x) if into else move(x, w)
                return []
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


def run(module, vectorlane=None, **_):
    """Every pytorchsim.convert_layout as its loops."""
    for op in [o for o in walk(module.operation) if o.name == CONVERT]:
        _convert_layout(module, vectorlane, op)
