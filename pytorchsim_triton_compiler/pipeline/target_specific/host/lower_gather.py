"""pytorchsim-lower-gather: every pytorchsim.gather as loops over the tile, init[i] = src[i with its `axis` coordinate
replaced by index[i]]."""
from mlir.dialects import arith, memref
from mlir.ir import IndexType, InsertionPoint, MemRefType

from ....support.passes import pass_name
from ....support.ir_utils import walk
from . import tiles as tl

NAME = pass_name(__name__)
GATHER = "pytorchsim.gather"

def _gather(op):
    """init[i] = src[i with its `axis` coordinate replaced by index[i]]."""
    from mlir.ir import IntegerAttr
    axis = IntegerAttr(op.attributes["axis"]).value
    src, index, dst = op.operands
    rest = [src, dst]
    shape = list(MemRefType(dst.type).shape)
    with InsertionPoint(op), op.location:
        def one(ivs, _):
            i = memref.LoadOp(index, ivs).result
            i = arith.IndexCastOp(IndexType.get(), i).result if not isinstance(i.type, IndexType) else i
            src_idx = [i if k == axis else v for k, v in enumerate(ivs)]
            for s, d in zip(rest[0::2], rest[1::2]):
                memref.StoreOp(memref.LoadOp(s, src_idx).result, d, ivs)
            return []
        tl.loops(shape, one)
    op.erase()


MARKERS = (GATHER,)


def run(module, **_):
    """Every pytorchsim.gather as its loops."""
    for op in [o for o in walk(module.operation) if o.name == GATHER]:
        _gather(op)
