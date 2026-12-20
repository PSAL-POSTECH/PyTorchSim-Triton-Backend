"""pytorchsim-lower-distributed-reduction: pytorchsim.distributed_reduction as loops over the tiles' banks (each column of
src folded over its rows by `by`, combined with dst, the answer in every lane's copy of dst)."""
from mlir.dialects import arith, memref
from mlir.ir import InsertionPoint, MemRefType

from ....support.passes import pass_name
from ....support.bank_layout import reduction_by
from ....support.ir_utils import walk
from . import spad, tiles as tl

NAME = pass_name(__name__)
DISTRIBUTED = "pytorchsim.distributed_reduction"
MARKERS = (DISTRIBUTED,)


def _distributed_reduction(module, lanes, op):
    """dst (a row every lane holds) = by(dst, the fold of src's rows by `by`), column by column, the fold in row
    order; the answer is written to every lane's copy of dst."""
    src, dst = op.operands
    by = reduction_by(op)
    ss, ds = list(MemRefType(src.type).shape), list(MemRefType(dst.type).shape)
    rows, srest, drest = ss[0], ss[1:], ds[1:]
    total = 1
    for s in srest:
        total *= s
    with InsertionPoint(op), op.location:
        def column(ivs, _):
            c = ivs[0]
            sidx, didx = tl.delinear(c, srest), tl.delinear(c, drest)
            f, at, _e = tl.locate(module, lanes, src, [spad.cst(0)] + sidx)
            first = memref.LoadOp(f, [at]).result

            def fold(rivs, carried):
                f2, at2, _ = tl.locate(module, lanes, src, [arith.AddIOp(rivs[0], spad.cst(1)).result] + sidx)
                return [tl.by(by, carried[0], memref.LoadOp(f2, [at2]).result)]
            (folded,) = tl.loops([rows - 1], fold, [first]) if rows > 1 else [first]
            f3, at3, _ = tl.locate(module, lanes, dst, [spad.cst(0)] + didx)
            new = tl.by(by, memref.LoadOp(f3, [at3]).result, folded)

            def put(lv, _):
                f4, at4, _ = tl.locate(module, lanes, dst, [spad.cst(0)] + didx, lane=lv[0])
                memref.StoreOp(new, f4, [at4])
                return []
            tl.loops([lanes], put)
            return []
        tl.loops([total], column)
    op.erase()


def run(module, vectorlane=None, **_):
    """Every pytorchsim.distributed_reduction as its loops."""
    for op in [o for o in walk(module.operation) if o.name == DISTRIBUTED]:
        _distributed_reduction(module, vectorlane, op)
