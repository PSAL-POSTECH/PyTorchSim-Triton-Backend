"""pytorchsim-lower-gather: every pytorchsim.gather as loops over the tile, init[i] = src[i with its `axis` coordinate
replaced by index[i]], and every pytorchsim.scatter as init[index[i]] = src[i], i in order."""
from mlir.dialects import arith, memref, scf
from mlir.ir import IndexType, InsertionPoint, MemRefType

from ....support.passes import pass_name
from ....support.ir_utils import walk
from . import tiles as tl

NAME = pass_name(__name__)
GATHER, SCATTER = "pytorchsim.gather", "pytorchsim.scatter"

def _gather(op):
    """init[i] = src[i with its `axis` coordinate replaced by index[i], or the entry there of a one-row index]."""
    from mlir.ir import IntegerAttr
    from ....dialect.pytorchsim import gathers_windows, reads_scalar_index
    axis = IntegerAttr(op.attributes["axis"]).value
    src, index, dst = op.operands
    windows, copied = gathers_windows(op), reads_scalar_index(op)
    rest = [src, dst]
    shape = list(MemRefType(dst.type).shape)
    with InsertionPoint(op), op.location:
        def one(ivs, _):
            at = [arith.MinUIOp(ivs[0], tl.cst(MemRefType(index.type).shape[0] - 1)).result] if copied else ivs
            i = memref.LoadOp(index, [tl.cst(0), ivs[axis]] if windows else at).result
            i = arith.IndexCastOp(IndexType.get(), i).result if not isinstance(i.type, IndexType) else i
            src_idx = [i if k == axis else v for k, v in enumerate(ivs)]
            for s, d in zip(rest[0::2], rest[1::2]):
                memref.StoreOp(memref.LoadOp(s, src_idx).result, d, ivs)
            return []
        tl.loops(shape, one)
    op.erase()


def _scatter(op):
    """init[index[i]] = src[i], one i after another, where index[i] is inside init: an element of a tile of one
    axis, a window of any other, whose axis is the first past the lanes that is more than one."""
    src, index, dst = op.operands
    shape, whole = list(MemRefType(src.type).shape), list(MemRefType(dst.type).shape)
    axis = 0 if len(shape) == 1 else next((d for d in range(1, len(shape)) if max(shape[d], whole[d]) > 1), 1)
    with InsertionPoint(op), op.location:
        def one(ivs, _):
            i = memref.LoadOp(index, ivs if len(shape) == 1 else [tl.cst(0), ivs[axis]]).result
            i = arith.IndexCastOp(IndexType.get(), i).result
            there = scf.IfOp(arith.CmpIOp(arith.CmpIPredicate.ult, i, tl.cst(whole[axis])).result)
            with InsertionPoint(there.then_block):
                memref.StoreOp(memref.LoadOp(src, ivs).result, dst, ivs[:axis] + [i] + ivs[axis + 1:])
                scf.YieldOp([])
            return []
        tl.loops(shape, one)
    op.erase()


MARKERS = (GATHER, SCATTER)


def run(module, **_):
    """Every pytorchsim.gather and pytorchsim.scatter as its loops."""
    for op in [o for o in walk(module.operation) if o.name in MARKERS]:
        (_gather if op.name == GATHER else _scatter)(op)
