"""pytorchsim-lower-strided-load: every pytorchsim.strided_load as `count` scalar loads `stride` elements apart from the
first element's address, the lanes of the vector past `count` zero."""
from mlir.dialects import arith
from mlir.ir import Attribute, DenseI64ArrayAttr, InsertionPoint, IntegerAttr, IntegerType, Operation, VectorType

from ....support.passes import pass_name
from ....support.ir_utils import walk
from . import tiles as tl

NAME = pass_name(__name__)
STRIDED_LOAD = "pytorchsim.strided_load"
MARKERS = (STRIDED_LOAD,)


def _strided_load(op):
    vt = VectorType(op.results[0].type)
    with InsertionPoint(op), op.location:
        zero = Attribute.parse(f"dense<0> : {vt}") if isinstance(vt.element_type, IntegerType) else \
            Attribute.parse(f"dense<0.0> : {vt}")
        acc = arith.ConstantOp(vt, zero).result
        for k, at in enumerate(tl.strided_elements(op, op.operands[0], list(op.operands)[1:], vt)):
            one = Operation.create("llvm.load", results=[vt.element_type], operands=[at],
                                   attributes={"alignment": IntegerAttr.get(IntegerType.get_signless(64), 1)}).results[0]
            acc = Operation.create("vector.insert", results=[vt], operands=[one, acc], attributes={
                "static_position": DenseI64ArrayAttr.get([k])}).results[0]
        op.results[0].replace_all_uses_with(acc)
    op.operation.erase()


def run(module, **_):
    """Every pytorchsim.strided_load as its scalar loads."""
    for op in [o for o in walk(module.operation) if o.name == STRIDED_LOAD]:
        _strided_load(op)
