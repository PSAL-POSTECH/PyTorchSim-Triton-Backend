"""pytorchsim-lower-reduction: pytorchsim.reduction, the fold of a vector's elements inside a lane, as the tpu folds it: a
halving tree down to width 1, combined with the accumulators, its element 0 read as the result."""
from mlir.ir import DenseI64ArrayAttr, InsertionPoint, Operation, VectorType

from ....support.passes import pass_name
from ....support.ir_utils import walk
from ....support.vector_loops import body_combine, build_reduce_tree, get_vector

NAME = pass_name(__name__)
LANE = "pytorchsim.reduction"


def _element0(vec):
    """Element 0 of `vec`, a vector<1>, as a scalar."""
    return Operation.create("vector.extract", results=[VectorType(vec.type).element_type], operands=[vec],
                            attributes={"static_position": DenseI64ArrayAttr.get([0])}).results[0]


def _lane_reduction(op):
    """results = the combiner folded over `vectors` by the halving tree, then with `accs`: the combiner's arguments are
    the vectors' elements, then the accumulators."""
    n = len(op.results)
    vecs, accs = list(op.operands)[:n], list(op.operands)[n:]
    loc = op.location
    shapes = [get_vector(v) for v in vecs]
    combine = body_combine(op, loc)
    with InsertionPoint(op), loc:
        answers = build_reduce_tree(vecs, shapes[0][0], [s[1] for s in shapes], combine, loc)
        answers = [_element0(a) for a in combine(answers, accs, 1)]
    for r, new in zip(op.results, answers):
        r.replace_all_uses_with(new)
    op.erase()


MARKERS = (LANE,)


def run(module, **_):
    """Every pytorchsim.reduction as its fold."""
    for op in [o for o in walk(module.operation) if o.name == LANE]:
        _lane_reduction(op)
