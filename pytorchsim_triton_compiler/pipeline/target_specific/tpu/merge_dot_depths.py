"""merge_dot_depths: dots that each add to the one before, over so few K that the lanes hold those of several, become
dots of several side by side on the lanes, which the matrix unit takes in fewer panels. Their weights are rows that
follow each other in one buffer, and their inputs rows of one buffer: the lanes past the first dot's read theirs from
copies of it moved over the lanes, so the inputs of a merged dot are a pytorchsim.padded_view of the buffer and its
copies."""
import math
from collections import namedtuple
from fractions import Fraction

from ....contract.target import MXU_REGISTERS_KEY
from ....dialect.pytorchsim import ConvertLayoutOp, PaddedViewOp, view_root
from ....support import matmul as mm
from ....support.bank_layout import build_a_scratchpad_alloc, get_rows_per_lane
from ....support.buffer_users import buffer_root
from ....support.ir_utils import elem_bits, elem_bytes, funcs, int_array, strides_and_offset, walk
from ....support.passes import pass_name
from .lower_dot import (
    UNITS_KEY, _chains, _erase_views, _operand, _padded_view_of, _rows_a_cycle, _transposed_weights, _unreshaped)
from .pipeline_loops import get_scratchpad_usage
from .xlu import permute_rate

NAME = pass_name(__name__)

MARKERS = mm.MATMUL_OPS


def run(module, *, subtarget, grid=(), **_opts):
    lanes = subtarget.vector_lanes
    for func in funcs(module):
        dots = [o for o in walk(func.operation) if o.name in mm.MATMUL_OPS and 1 < mm.get_mnk(o)[2] <= lanes // 2]
        for chain in _chains(dots, lanes, grid):
            _merge(func, chain, subtarget)
    return module


def _merge(func, chain, subtarget):
    """The dots of `chain` as many side by side as the units are done with soonest (_count_side_by_side), where their
    operands are rows of one buffer each, the inputs' walked alike, and the weights' follow each other."""
    from mlir.ir import MemRefType
    K, count = mm.get_mnk(chain[0])[2], len(chain)
    if count < 2 or _transposed_weights(chain[0]):
        return
    inputs, weights = [_inputs_of(o.operands[0]) for o in chain], [_rows_of(o.operands[1]) for o in chain]
    if None in inputs + weights or _walk_of(inputs) is None or \
            len({(buffer_root(x.buffer), x.base) for x in inputs}) > 1 or \
            any((buffer_root(b.buffer), b.base, b.pitch, b.first) !=
                (buffer_root(a.buffer), a.base, a.pitch, a.first + K) for a, b in zip(weights, weights[1:])):
        return
    widest = max((x.buffer for x in inputs), key=lambda v: MemRefType(v.type).shape[1])
    inputs = [x._replace(buffer=widest) for x in inputs]
    side = _count_side_by_side(chain, _count_copies(func, inputs[0].buffer, subtarget), subtarget)
    if side < 2:
        return
    # The dots left over go first where that is a panel more either way: it reads no copy, so the copies are made
    # while the unit takes it.
    rest = count % side
    first = rest if count // side % int(subtarget.cp[MXU_REGISTERS_KEY]) == 0 else 0
    edges = sorted({0, count, *range(first, count + 1, side)})
    groups = [range(a, b) for a, b in zip(edges, edges[1:])]
    copies = [_build_copy(func, chain[0], [inputs[g[j]] for g in groups if len(g) > j], j * K, K, subtarget)
              for j in range(1, max(len(g) for g in groups))]
    for g in groups:
        if len(g) > 1:
            _build_merged([chain[k] for k in g], [inputs[k] for k in g], weights[g[0]], copies)


def _count_copies(func, buffer, subtarget):
    """How many copies of `buffer` a lane's scratchpad holds beside what `func` takes of it."""
    from mlir.ir import MemRefType
    used, budget = get_scratchpad_usage(func, subtarget)
    size = get_rows_per_lane(buffer, subtarget.vector_lanes) * elem_bytes(MemRefType(buffer.type).element_type)
    return max(budget - used, 0) // size


def _count_side_by_side(chain, copies, subtarget):
    """How many of `chain`'s dots go side by side, with at most `copies` of their inputs: as many as take the fewest
    cycles, of the matrix unit's arrays to take the inputs once a panel and of the cross-lane unit to copy as many rows
    for each dot of those but the first."""
    M, _, K = mm.get_mnk(chain[0])
    fmt, _, elt = _operand(chain[0], 0)
    rate, regs, lanes = permute_rate(subtarget, elt), int(subtarget.cp[MXU_REGISTERS_KEY]), subtarget.vector_lanes
    if rate is None or not fmt:
        return 1
    panel = Fraction(M, int(subtarget.cp.get(UNITS_KEY, 1)) * _rows_a_cycle(subtarget.cp, regs, fmt))
    latency, width = rate

    def cycles(side):
        panels = -(-len(chain) // (side * regs))
        return panels * panel + (side - 1) * Fraction(M, width) + (side > 1) * latency
    return min(range(1, min(lanes // K, copies + 1) + 1), key=cycles)


# Where a dot operand's rows are: the buffer, or a view of it from the row `base` on, an index value known only at run
# time (else None); the row of that which is their first; and its rows from one lane round to the next.
_Rows = namedtuple("_Rows", "buffer base first pitch")


def _rows_of(v):
    """The _Rows of the dot operand `v`; None where they are no run of its buffer's, or where they are is not known."""
    from mlir.ir import ShapedType
    so, dynamic = strides_and_offset(v), ShapedType.get_dynamic_stride_or_offset()
    if so is None or dynamic in so[0] or so[0][1] != 1:
        return None
    if so[1] != dynamic:
        return _Rows(view_root(v), None, so[1], so[0][0])
    cast = _unreshaped(v)
    if cast is None or cast.name != "memref.reinterpret_cast" or len(cast.operands) != 2:
        return None
    return _Rows(v, cast.operands[1], 0, so[0][0])


# The rows a dot reads as its inputs, as a padded_view states them: of `buffer` (_Rows, with its `base`) from its row
# `start` on, walked by axes of `sizes` in steps of `strides`, those within `bounds`, all in its rows [`low`, `high`).
# `sizes` is () where the rows follow each other and every one is the buffer's.
_Inputs = namedtuple("_Inputs", "buffer base start sizes strides bounds low high")


def _inputs_of(v):
    """The _Inputs of the dot operand `v`; None where they are not one lane round's of a buffer [lanes, rows]."""
    from mlir.ir import MemRefType
    view = _padded_view_of(v)
    at = _rows_of(v if view is None else view.operands[0])
    if at is None or view is not None and len(view.operands) > 1:
        return None
    if view is None:
        sizes, strides, bounds, start = (), (), (), at.first
        low, high = start, start + MemRefType(v.type).shape[1]
    else:
        sizes = tuple(MemRefType(view.results[0].type).shape[1:])
        strides, bounds = tuple(int_array(view.attributes["strides"])), tuple(int_array(view.attributes["bounds"]))
        start = at.first + int_array(view.attributes["starts"])[0]
        low = start + sum(b * s for b, s in zip(bounds[::2], strides))
        high = start + sum((b - 1) * s for b, s in zip(bounds[1::2], strides)) + 1
    shape = MemRefType(at.buffer.type).shape
    if len(shape) != 2 or high > shape[1]:
        return None
    return _Inputs(at.buffer, at.base, start, sizes, strides, bounds, low, high)


def _walk_of(inputs):
    """(The sizes, the strides) of the axes that walk the rows of all of `inputs`, or None where no one walk does: rows
    that follow each other are walked by any axes whose steps they fill."""
    walks = {(x.sizes, x.strides) for x in inputs if x.sizes}
    if len(walks) > 1:
        return None
    sizes, strides = walks.pop() if walks else ((), ())
    dense = tuple(math.prod(sizes[k + 1:]) for k in range(len(sizes)))
    return (sizes, strides) if strides == dense or all(x.sizes for x in inputs) else None


def _build_copy(func, dot, read, lane, K, subtarget):
    """(A copy, made ahead of `dot`, of the registers of the inputs' buffer that hold the rows of `read` (_Inputs), its
    first `K` lanes moved to those from `lane` on; the row of the buffer its first is)."""
    from mlir.dialects import memref
    from mlir.ir import InsertionPoint, MemRefType
    buffer = read[0].buffer
    ty = MemRefType(buffer.type)
    rows, step = ty.shape[1], subtarget.vlen_bits // elem_bits(ty.element_type)
    first = min(x.low for x in read) // step * step
    count = min(rows, -(-max(x.high for x in read) // step) * step) - first
    copy = build_a_scratchpad_alloc(func, [lane + K, count], ty.element_type)
    with InsertionPoint(dot), dot.location:
        source = memref.subview(buffer, [0, first], [K, count], [1, 1])
        ConvertLayoutOp(None, source, copy, [0, 1], [0, 1], static_offsets=[lane, 0], static_sizes=[K, count],
                        static_strides=[1, 1], into_window=True)
    return copy, first


def _build_merged(dots, inputs, weights, copies):
    """`dots`, which read `inputs` (_Inputs) and weights that follow each other from `weights` (_Rows) on, as one dot,
    the last of them: the lanes past the first one's read `copies` (_build_copy)."""
    from mlir.dialects import memref
    from mlir.ir import InsertionPoint, MemRefType, StridedLayoutAttr
    from ...target_independent.merge_dot_rows import reassociation
    last, (M, N, K) = dots[-1], mm.get_mnk(dots[0])
    sizes, strides = _walk_of(inputs)
    if not sizes:
        sizes, strides = (M,), (1,)
    whole = [b for n in sizes for b in (0, n)]
    read = [list(dot.operands)[:2] for dot in dots]
    a, b = (MemRefType(v.type) for v in read[-1])
    depth = len(dots) * K
    sources = [(inputs[0].buffer, 0), *copies[:len(dots) - 1]]
    with InsertionPoint(last), last.location:
        view = PaddedViewOp(MemRefType.get([depth, *sizes], a.element_type, memory_space=a.memory_space),
                            [buffer for buffer, _ in sources],
                            [x.start - first for x, (_, first) in zip(inputs, sources)], list(strides),
                            [b for x in inputs for b in x.bounds or whole]).result
        if len(sizes) > 1:
            view = memref.CollapseShapeOp(MemRefType.get([depth, M], a.element_type, memory_space=a.memory_space), view,
                                          reassociation([[0], list(range(1, len(sizes) + 1))])).result
        layout = StridedLayoutAttr.get(weights.first, [weights.pitch, 1])
        rows = memref.ReinterpretCastOp(MemRefType.get([N, depth], b.element_type, layout, b.memory_space),
                                        weights.buffer, [], [], [], [weights.first], [N, depth],
                                        [weights.pitch, 1]).result
    last.operands[0], last.operands[1] = view, rows
    for dot in dots[:-1]:
        dot.erase()
    for v in [v for pair in read for v in pair]:
        _erase_views(v)
