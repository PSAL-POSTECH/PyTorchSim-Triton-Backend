"""tpu-verify-math-lowered: every math op the passes left is one the base ISA has an instruction for."""
from ...passes.utils.ir_utils import ops_held
from ...passes.utils.math_ops import MathUnlowered, unlowered_math

CHECK = True


def run(module, *, subtarget, **_):
    math = unlowered_math(ops_held(module))
    if math:
        raise MathUnlowered(
            f"{', '.join(math)} reached the end of the target's PASSES on {subtarget.name} (isa "
            f"{', '.join(subtarget.isa)}): the base ISA has no instruction for it, the target's passes do not "
            f"lower it, and no expansion of it exists here")
    return module
