"""pytorchsim-lower-convert-layout: every pytorchsim.convert_layout as loops over the tiles, each element of the walk
(layout_convert.pairs_of's: the destination's logical shape, the window's smaller side, or the flat logical order of a
reshape) read at its logical place in the source and written at its logical place in the destination; a shift, each row
of the lanes the two sides fill."""
from mlir.dialects import arith, memref
from mlir.ir import InsertionPoint, MemRefType

from ....support.passes import pass_name
from ....support.ir_utils import walk
from ....support.layout_convert import lane_shift_of
from . import tiles as tl

NAME = pass_name(__name__)
CONVERT = "pytorchsim.convert_layout"

def _convert_layout(op, lanes):
    """dst = src as layout_convert.pairs_of says: each element of the walk (the destination's logical shape, the
    window's smaller side, or the flat logical order of a reshape) read at its logical place in the source and
    written at its logical place in the destination."""
    from mlir.ir import DenseI64ArrayAttr
    from ....support.indexing_maps import get_kept_axes
    src, dst = op.operands[0], op.operands[1]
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

        if lane_shift_of(op) is not None:
            _shift(src, dst, lane_shift_of(op), lanes)
        elif "added_dims" in at:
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
            tl.loops(small, win)
        elif ss != ds:
            total = 1
            for s in ss:
                total *= s
            tl.loops([total], lambda f, _: move(tl.delinear(f[0], ss), tl.delinear(f[0], ds)) or [])
        else:
            tl.loops(ds, lambda w, _: move(w, w) or [])
    op.erase()


def _shift(src, dst, by, lanes):
    """Each lane l of `dst` takes what `src` has in lane l + `by`, around, where `src` has that lane."""
    from mlir.dialects import scf
    held, shape = MemRefType(src.type).shape[0], list(MemRefType(dst.type).shape)

    def move(at, _):
        lane = arith.RemUIOp(arith.AddIOp(at[0], by).result, tl.cst(lanes)).result
        there = scf.IfOp(arith.CmpIOp(arith.CmpIPredicate.ult, lane, tl.cst(held)).result)
        with InsertionPoint(there.then_block):
            memref.StoreOp(memref.LoadOp(src, [lane, *at[1:]]).result, dst, at)
            scf.YieldOp([])
        return []
    tl.loops(shape, move)


MARKERS = (CONVERT,)


def run(module, *, subtarget, **_):
    """Every pytorchsim.convert_layout as its loops."""
    for op in [o for o in walk(module.operation) if o.name == CONVERT]:
        _convert_layout(op, subtarget.vector_lanes)
