"""pytorchsim-verify-lowered-ops: where a target's passes end, every layout convert, every math function and every
pytorchsim op its units compute is its own op, which every pass after them assumes (the FORBIDS declared here is the
whole check)."""
from ...dialect.pytorchsim import ConvertLayoutOp, GatherOp, LaneIdOp, ScatterOp
from ...support import matmul
from ...support.bank_layout import DISTRIBUTED_REDUCTION_OP
from ...support.math_ops import STANDARD

CHECK = True
FORBIDS = matmul.MATMUL_OPS + (LaneIdOp.OPERATION_NAME, DISTRIBUTED_REDUCTION_OP, GatherOp.OPERATION_NAME,
                               ScatterOp.OPERATION_NAME,
                               ConvertLayoutOp.OPERATION_NAME) + tuple(STANDARD)


def run(module, **_):
    return module
