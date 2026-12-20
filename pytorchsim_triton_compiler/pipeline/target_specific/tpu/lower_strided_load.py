"""tpu-lower-strided-load: every pytorchsim.strided_load replaced by the togsim.access record of its buffer and an
llvm.intr.experimental.vp.strided.load of the same vector, `stride` elements apart: no pytorchsim.strided_load is left."""
from mlir.ir import InsertionPoint, Operation

from ....support.passes import pass_name
from ....support.ir_utils import walk
from . import strided_access

NAME = pass_name(__name__)
STRIDED_LOAD = "pytorchsim.strided_load"
MARKERS = FORBIDS = (STRIDED_LOAD,)


def run(module, **_):
    """Each strided load as its record and its intrinsic."""
    for op in [o for o in walk(module.operation) if o.name == STRIDED_LOAD]:
        with InsertionPoint(op):
            ptr, tail = strided_access.lower(op, load=True)
            got = Operation.create("llvm.intr.experimental.vp.strided.load", results=[op.results[0].type],
                                   operands=[ptr] + tail).results[0]
        op.results[0].replace_all_uses_with(got)
        op.operation.erase()
