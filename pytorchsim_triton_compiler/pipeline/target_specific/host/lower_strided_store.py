"""pytorchsim-lower-strided-store: every pytorchsim.strided_store as `count` scalar stores `stride` elements apart from the
first element's address."""
from mlir.ir import DenseI64ArrayAttr, InsertionPoint, IntegerAttr, IntegerType, Operation, VectorType

from ....support.passes import pass_name
from ....support.ir_utils import walk
from . import tiles as tl

NAME = pass_name(__name__)
STRIDED_STORE = "pytorchsim.strided_store"
MARKERS = (STRIDED_STORE,)


def _strided_store(op):
    vec = op.operands[0]
    vt = VectorType(vec.type)
    with InsertionPoint(op), op.location:
        for k, at in enumerate(tl.strided_elements(op, op.operands[1], list(op.operands)[2:], vt)):
            one = Operation.create("vector.extract", results=[vt.element_type], operands=[vec], attributes={
                "static_position": DenseI64ArrayAttr.get([k])}).results[0]
            Operation.create("llvm.store", operands=[one, at],
                             attributes={"alignment": IntegerAttr.get(IntegerType.get_signless(64), 1)})
    op.operation.erase()


def run(module, **_):
    """Every pytorchsim.strided_store as its scalar stores."""
    for op in [o for o in walk(module.operation) if o.name == STRIDED_STORE]:
        _strided_store(op)
