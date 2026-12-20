"""host-lower-program-id: every pytorchsim.program_id as the kernel's trailing grid argument, run after the passes that
read the op's range (lower_dot)."""
from ...dialect.pytorchsim import ProgramIdOp
from ...passes.utils.liveness import lower_program_ids

MARKERS = (ProgramIdOp.OPERATION_NAME,)


def run(module, **_):
    """Each program_id its argument."""
    lower_program_ids(module)
