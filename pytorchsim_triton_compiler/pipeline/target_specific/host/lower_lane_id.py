"""pytorchsim-lower-lane-id: pytorchsim.lane_id as the index of the lane loop it sits in, in every element."""
from mlir.dialects import arith, vector
from mlir.ir import IndexType, InsertionPoint, VectorType

from ....support.passes import pass_name
from ....support.ir_utils import walk
from . import tiles as tl

NAME = pass_name(__name__)
LANE_ID = "pytorchsim.lane_id"
MARKERS = (LANE_ID,)


def _lane_id(op):
    """The lane a loop over the lanes runs in, in every element."""
    vt = VectorType(op.results[0].type)
    with InsertionPoint(op), op.location:
        lane = tl.lane_of(op)
        one = lane if isinstance(vt.element_type, IndexType) else arith.IndexCastOp(vt.element_type, lane).result
        wide = vector.BroadcastOp(vt, one).result
    op.results[0].replace_all_uses_with(wide)
    op.erase()


def run(module, **_):
    """Every pytorchsim.lane_id as its lane."""
    for op in [o for o in walk(module.operation) if o.name == LANE_ID]:
        _lane_id(op)
