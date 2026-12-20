"""lower_lane_id: every `pytorchsim.lane_id` onto the lane-index unit's number (misc.lane_idx), cast to the op's
element type and cut to its width."""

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
        _rewrite(op)
    return module


def _rewrite(op):
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint, IntegerAttr, IntegerType, VectorType
    from mlir.ir import DenseI64ArrayAttr, Operation
    vt = VectorType(op.results[0].type)
    i64_ty = IntegerType.get_signless(64)
    w = vt.shape[0]
    wide = w if not w & (w - 1) else 1 << (w - 1).bit_length()   # the unit takes a power of two
    with InsertionPoint(op):
        rvl = arith.ConstantOp(i64_ty, IntegerAttr.get(i64_ty, wide)).result
        lane = lane_number(rvl, wide)
        if wide != w:
            lane = Operation.create(
                "vector.shuffle", results=[VectorType.get([w], VectorType(lane.type).element_type)],
                operands=[lane, lane],
                attributes={"mask": DenseI64ArrayAttr.get(list(range(w)))}).results[0]
        elem = vt.element_type
        if isinstance(elem, IntegerType) and IntegerType(elem).width < 64:
            idx = arith.TruncIOp(vt, lane).result
        elif isinstance(elem, IntegerType):
            idx = lane
        else:
            idx = arith.IndexCastOp(vt, lane).result
    op.results[0].replace_all_uses_with(idx)
    op.erase()
