"""pytorchsim-lower-strided-store: every pytorchsim.strided_store as the vector stored whole into a buffer, then a loop of
`count` scalar copies from it, `stride` elements apart from the first element."""
from mlir.dialects import memref, scf, vector
from mlir.ir import InsertionPoint, VectorType

from ....support.passes import pass_name
from ....support.ir_utils import walk
from . import tiles as tl

NAME = pass_name(__name__)
STRIDED_STORE = "pytorchsim.strided_store"
MARKERS = (STRIDED_STORE,)


def _strided_store(op):
    vt = VectorType(op.operands[0].type)
    with InsertionPoint(op), op.location:
        view, count, buf = tl.strided_view(op, op.operands[1], list(op.operands)[2:], vt)
        vector.StoreOp(op.operands[0], buf, [tl.cst(0)])
        loop = scf.ForOp(tl.cst(0), tl.cst(count), tl.cst(1))
        with InsertionPoint(loop.body):
            k = loop.induction_variable
            memref.StoreOp(memref.LoadOp(buf, [k]).result, view, [k])
            scf.YieldOp([])
    op.operation.erase()


def run(module, **_):
    """Every pytorchsim.strided_store as its loop of scalar copies."""
    for op in [o for o in walk(module.operation) if o.name == STRIDED_STORE]:
        _strided_store(op)
