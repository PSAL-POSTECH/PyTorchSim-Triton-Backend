"""pytorchsim-lower-reduction: pytorchsim.reduction, the fold of a vector's elements inside a lane, as a loop over them."""
from mlir.dialects import scf
from mlir.ir import DenseI64ArrayAttr, InsertionPoint, Operation, ShapedType, VectorType

from ....support.passes import pass_name
from ....support.ir_utils import clone_ops, walk
from . import spad

NAME = pass_name(__name__)
LANE = "pytorchsim.reduction"


def _element(vec, at):
    """Element `at` (an index value) of `vec`."""
    dynamic = ShapedType.get_dynamic_stride_or_offset()
    return Operation.create("vector.extract", results=[VectorType(vec.type).element_type], operands=[vec, at],
                            attributes={"static_position": DenseI64ArrayAttr.get([dynamic])}).results[0]


def _lane_reduction(op):
    """results = the combiner folded over every element of `vectors`, starting from `accs`: the combiner's arguments are
    the vectors' elements, then the accumulators."""
    n = len(op.results)
    vecs, accs = list(op.operands)[:n], list(op.operands)[n:]
    body = op.regions[0].blocks[0]
    body_ops = [o.operation for o in body.operations]
    yielded = body_ops[-1]
    count = VectorType(vecs[0].type).shape[0]
    with InsertionPoint(op), op.location:
        loop = scf.ForOp(spad.cst(0), spad.cst(count), spad.cst(1),
                         [_element(a, spad.cst(0)) for a in accs])
        with InsertionPoint(loop.body):
            elems = [_element(v, loop.induction_variable) for v in vecs]
            mapping = dict(zip(body.arguments, elems + list(loop.inner_iter_args)))
            clone_ops(body_ops[:-1], mapping, InsertionPoint(loop.body))
            scf.YieldOp([mapping.get(v, v) for v in yielded.operands])
    for r, new in zip(op.results, loop.results):
        r.replace_all_uses_with(new)
    op.erase()


MARKERS = (LANE,)


def run(module, **_):
    """Every pytorchsim.reduction as its loop."""
    for op in [o for o in walk(module.operation) if o.name == LANE]:
        _lane_reduction(op)
