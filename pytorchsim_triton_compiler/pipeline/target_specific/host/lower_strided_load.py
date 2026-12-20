"""pytorchsim-lower-strided-load: every pytorchsim.strided_load as a loop of `count` scalar copies, `stride` elements apart
from the first element, into a buffer the vector is then loaded from whole, the lanes of the vector past `count` zero."""
from mlir.dialects import arith, memref, scf, vector
from mlir.ir import Attribute, InsertionPoint, IntegerType, VectorType

from ....support.passes import pass_name
from ....support.ir_utils import walk
from . import tiles as tl

NAME = pass_name(__name__)
STRIDED_LOAD = "pytorchsim.strided_load"
MARKERS = (STRIDED_LOAD,)


def _strided_load(op):
    vt = VectorType(op.results[0].type)
    with InsertionPoint(op), op.location:
        view, count, buf = tl.strided_view(op, op.operands[0], list(op.operands)[1:], vt)
        if count < vt.shape[0]:
            zero = "0" if isinstance(vt.element_type, IntegerType) else "0.0"
            vector.StoreOp(arith.ConstantOp(vt, Attribute.parse(f"dense<{zero}> : {vt}")).result, buf, [tl.cst(0)])
        loop = scf.ForOp(tl.cst(0), tl.cst(count), tl.cst(1))
        with InsertionPoint(loop.body):
            k = loop.induction_variable
            memref.StoreOp(memref.LoadOp(view, [k]).result, buf, [k])
            scf.YieldOp([])
        op.results[0].replace_all_uses_with(vector.LoadOp(vt, buf, [tl.cst(0)]).result)
    op.operation.erase()


def run(module, **_):
    """Every pytorchsim.strided_load as its loop of scalar copies."""
    for op in [o for o in walk(module.operation) if o.name == STRIDED_LOAD]:
        _strided_load(op)
