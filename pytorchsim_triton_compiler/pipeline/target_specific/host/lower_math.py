"""pytorchsim-lower-math: every pytorchsim.math op as the standard math or arith op it stands for, which the host's codegen
compiles to LLVM's intrinsics and libm."""

from ....support.ir_utils import walk
from ....support.math_ops import STANDARD, reissue
from ....support.passes import pass_name

NAME = pass_name(__name__)

FORBIDS = tuple(STANDARD)

MARKERS = FORBIDS


def run(module, **_):
    """Each pytorchsim.math op reissued where it stands."""
    for op in [o for o in walk(module.operation) if o.name in STANDARD]:
        reissue(op, STANDARD[op.name])
    return module
