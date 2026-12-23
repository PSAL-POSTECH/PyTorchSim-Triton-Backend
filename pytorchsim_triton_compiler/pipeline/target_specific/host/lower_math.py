"""pytorchsim-lower-math: every pytorchsim.math op as the standard math or arith op it stands for, which the host's codegen
compiles to LLVM's intrinsics and libm. A standard math op the base ISA has no instruction for is refused first, as
the tpu refuses it."""

from ....support.ir_utils import ops_held, walk
from ....support.math_ops import STANDARD, MathUnlowered, reissue, unlowered_math
from ....support.passes import pass_name

NAME = pass_name(__name__)

FORBIDS = tuple(STANDARD)


def run(module, *, subtarget, **_):
    """Each pytorchsim.math op reissued where it stands, after the math the base ISA has no instruction for is refused."""
    math = unlowered_math(ops_held(module))
    if math:
        raise MathUnlowered(
            f"{', '.join(math)} reached the start of lower-math on {subtarget.name} (isa "
            f"{', '.join(subtarget.isa)}): the base ISA has no instruction for it, the target's passes do not "
            f"lower it, and no expansion of it exists here")
    for op in [o for o in walk(module.operation) if o.name in STANDARD]:
        reissue(op, STANDARD[op.name])
    return module
