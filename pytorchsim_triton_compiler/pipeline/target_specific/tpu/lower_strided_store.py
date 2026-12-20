"""tpu-lower-strided-store: every pytorchsim.strided_store replaced by the togsim.access record of its buffer and an
llvm.intr.experimental.vp.strided.store of the same vector, `stride` elements apart: no pytorchsim.strided_store is left."""
from mlir.ir import InsertionPoint, Operation

from ....support.passes import pass_name
from ....support.ir_utils import walk
from . import strided_access

NAME = pass_name(__name__)
STRIDED_STORE = "pytorchsim.strided_store"
MARKERS = FORBIDS = (STRIDED_STORE,)


def run(module, **_):
    """Each strided store as its record and its intrinsic."""
    for op in [o for o in walk(module.operation) if o.name == STRIDED_STORE]:
        with InsertionPoint(op):
            ptr, tail = strided_access.lower(op, load=False)
            Operation.create("llvm.intr.experimental.vp.strided.store", results=[],
                             operands=[op.operands[0], ptr] + tail)
        op.operation.erase()
