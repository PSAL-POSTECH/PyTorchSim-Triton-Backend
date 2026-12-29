"""lower_lane_id: every `pytorchsim.lane_id` onto the lane-index unit's number (misc.lane_idx), one register of the 64
bits the unit writes, cast to the op's element type and repeated over its width: a lane's elements are all alike."""

from ....dialect.pytorchsim import LaneIdOp
from ....support.ir_utils import walk
from .units import lane_number
from ....support.passes import pass_name  # noqa: E402

NAME = pass_name(__name__)

FORBIDS = (LaneIdOp.OPERATION_NAME,)

MARKERS = FORBIDS


def run(module, *, subtarget, **_):
    """Each lane_id replaced where it stands."""
    for op in [o for o in walk(module.operation) if o.name == LaneIdOp.OPERATION_NAME]:
        _rewrite(op, subtarget.vlen_bits)
    return module


def _rewrite(op, vlen):
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint, IntegerAttr, IntegerType, VectorType
    from mlir.ir import DenseI64ArrayAttr, Operation
    vt = VectorType(op.results[0].type)
    i64_ty = IntegerType.get_signless(64)
    w = vt.shape[0]
    made = min(1 << (w - 1).bit_length(), vlen // 64)       # the unit takes a power of two
    ty = VectorType.get([made], vt.element_type)
    with InsertionPoint(op):
        rvl = arith.ConstantOp(i64_ty, IntegerAttr.get(i64_ty, made)).result
        idx = lane_number(rvl, made)
        if not isinstance(vt.element_type, IntegerType):
            idx = arith.IndexCastOp(ty, idx).result
        elif IntegerType(vt.element_type).width < 64:
            idx = arith.TruncIOp(ty, idx).result
        if made != w:
            idx = Operation.create(
                "vector.shuffle", results=[vt], operands=[idx, idx],
                attributes={"mask": DenseI64ArrayAttr.get([k % made for k in range(w)])}).results[0]
    op.results[0].replace_all_uses_with(idx)
    op.erase()
