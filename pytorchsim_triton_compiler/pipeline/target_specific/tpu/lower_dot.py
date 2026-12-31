"""lower_dot: every pytorchsim.dot onto the matrix unit (tpu/mxu.hpp), an array R lane tiles wide and deep
(R from the machine file) fed by vmatprep/vmatpush/vmatmul and drained by vpop."""
import sys
from collections import namedtuple

from ... import toolchain
from ....contract.stop import Reason, Refusal
from ....contract.target import MXU_REGISTERS_KEY

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402

from ....support import matmul as mm  # noqa: E402
from . import pack as lib_pack  # noqa: E402
from . import mxu  # noqa: E402
from .fused_body import FusedBody  # noqa: E402
from .to_vcix import E5M2_RD  # noqa: E402
from .legalize_float_types import FP8_OPERAND_ATTRS  # noqa: E402
from .pytorchsim_tpu import (  # noqa: E402
    MxuMatmulOp, MxuPopOp, MxuPrepMskOp, MxuPrepOp, MxuPushOp,
    MxuPushXposeOp)
from ....support.bank_layout import (  # noqa: E402
    allocate_in, bank_and_base, bank_layout, bank_strides, bank_view, is_a_scratchpad_alloc, view_of_slot)
from ....support.ir_utils import (  # noqa: E402
    FUSED_DOT_OP, array_kind, build_trip_loop, const_index, elem_bits, indexing_maps, linear, strides_and_offset,
    transfer_read, transfer_write, zero_of)
from ....support.vcix import bitcast, i64 as a64  # noqa: E402
from ....support.passes import pass_name  # noqa: E402

NAME = pass_name(__name__)

FORBIDS = mm.MATMUL_OPS

MARKERS = FORBIDS

# The operand formats the unit takes (the mxu ops' `format`): int8, 8-bit floats and bf16; SINGLES (f32), a row a word,
# only where the machine states SINGLES_KEY, and the lowering gives it to inputs alone (_single_words). Any other f32
# operand is pushed and streamed as bf16 words, rounded as they are read (_words). A pop's is POP_SINGLES (f32) or
# FORMAT_INT8 (int32).
SINGLES = 0
POP_SINGLES, FORMAT_INT8, FORMAT_E4M3, FORMAT_BF16 = 0, 1, 2, 3
FORMAT_E5M2 = FORMAT_E4M3 | E5M2_RD
ROWS_A_WORD = {FORMAT_INT8: 4, FORMAT_E4M3: 4, FORMAT_BF16: 2}
MACS_MEMBER = {FORMAT_INT8: "int8", FORMAT_E4M3: "fp8", FORMAT_BF16: "bf16"}


# The model's keys the lowering reads from the subtarget's coprocessor block: each array's queue size, which
# the subtarget must state, and its delay in cycles, which it may.
QUEUE_KEY, DELAY_KEY = "tpu_mxu_queue_entries", "tpu_mxu_delay_cycles"
# The registers an operand spans, which the subtarget must state; the formats the unit has, the members of its
# multiply-accumulate mapping (an 8-bit float dot needs its fp8).
REGISTERS_KEY, MACS_KEY = MXU_REGISTERS_KEY, "tpu_mxu_macs_per_pe"
# Whether the unit takes singles, each rounded to bf16 as it enters, at bf16's rows a cycle (unstated: it does not).
SINGLES_KEY = "tpu_mxu_single_inputs"
# Arrays of the unit: with two, a dot's K pairs go to them by twos and one pop takes both sums, or its N pairs by
# twos where that leaves each array less of the dot (_spread), as the v6e gives each array half the panels.
UNITS_KEY = "tpu_mxu_units"
# The array a unit op is for (rd[3:0], a vpop's rs2) and a vpop that adds the next array's rows ([3]).
ARRAY_ATTR, ADD_ATTR = "array", "add"
Shape = namedtuple("Shape", "registers")


def _stated(subtarget):
    """(queue entries, delay cycles or None) from the subtarget's coprocessor block; refused, by the key's
    name, when it does not state the queue size."""
    from ....contract.target import TargetError
    if QUEUE_KEY not in subtarget.cp:
        raise TargetError(f"{subtarget.name}: the coprocessor block does not state {QUEUE_KEY}, which "
                          f"{NAME} schedules the matrix unit's stream by")
    return int(subtarget.cp[QUEUE_KEY]), (int(subtarget.cp[DELAY_KEY]) if DELAY_KEY in subtarget.cp
                                         else None)


def _shape(subtarget):
    """The subtarget's Shape; refused, by key, when the registers are unstated or R is not 1 or 2."""
    from ....contract.target import TargetError
    if REGISTERS_KEY not in subtarget.cp:
        raise TargetError(f"{subtarget.name}: the coprocessor block does not state {REGISTERS_KEY}, the "
                          f"matrix unit's shape {NAME} builds the stream for")
    shape = Shape(int(subtarget.cp[REGISTERS_KEY]))
    if shape.registers not in (1, 2):
        raise TargetError(f"{subtarget.name}: {REGISTERS_KEY} is {shape.registers}; an operand is one "
                          f"register or two")
    return shape


def _refuse_fp8_unstated(subtarget, op):
    """An 8-bit float dot on a machine whose MACS_KEY has no fp8 member: the unit has no such format."""
    from ....contract.target import TargetError
    if any(a in op.attributes for a in FP8_OPERAND_ATTRS) and "fp8" not in (subtarget.cp.get(MACS_KEY) or {}):
        raise TargetError(f"{subtarget.name}: {MACS_KEY} has no fp8, so its matrix unit takes no 8-bit float "
                          f"operand: {op}")


def run(module, *, subtarget, grid=(), **_):
    """Every matmul in `module` lowered in place, in three steps over the whole function.

    1. Shape: a loop around a dot (Inductor's mm template walks K in blocks) gives its first trip apart
       (_peel_first_trips), the only one whose C is known before.
    2. What each dot needs, decided for every dot before any is rewritten (_facts), on two rules:
       nothing is computed that nobody reads or that is known -- the lane tiles past the
       operands' data, a C known to be zero, a zero fill every later write covers -- and a value
       is used where it is made -- a fused dot's body at the last pops, a panel the unit still holds.
    3. Each dot rewritten as a stream of its own; the fills step 2 found dead go.
    `grid` is the launch grid, which bounds the program ids a masked load's bounds are made of. An
    input and a pop are one register each."""
    from ....support.ir_utils import walk
    vectorlane, vlen = subtarget.vector_lanes, subtarget.vlen_bits
    queue_entries, delay = _stated(subtarget)
    shape = _shape(subtarget)
    _peel_first_trips(module)
    dots = [o for o in walk(module.operation) if o.name in mm.MATMUL_OPS]
    arrays = int(subtarget.cp.get(UNITS_KEY, 1))
    facts = [_facts(o, dots[i - 1] if i else None, vectorlane, vlen, grid) for i, o in enumerate(dots)]
    dead = mxu.dead_initializers([f.init for f in facts if f.init is not None])
    dead += [nest for o, f in zip(dots, facts) for nest in _fills_past_live(o, f.live[1], vectorlane)]
    units = []
    zeroed = [o.operation for o, f in zip(dots, facts) if f.init is not None]
    for o, f in zip(dots, facts):
        _refuse_fp8_unstated(subtarget, o)
        units.append(_prepare(o, vectorlane, vlen, queue_entries, f, shape.registers, arrays,
                              bool(int(subtarget.cp.get(SINGLES_KEY, 0))), zeroed))
    held, joined = None, []
    for i, (o, u, f) in enumerate(zip(dots, units, facts)):
        joined.append(i)
        if i + 1 < len(dots) and _joins(dots, units, facts, joined, i + 1, vectorlane):
            continue
        if len(joined) > 1:
            _join(u, [units[k] for k in joined], f.live, arrays)
            f = f._replace(follows=False)
        held, ip, walks = held if f.follows else None, _walk_batch(u, ir.InsertionPoint(o.operation)), _k_walks(u)
        for k_parts in walks:
            held = _build_dot(u, ip, u.n_parts, k_parts, u.half or u.inputs,
                              _lag(vectorlane, u.rows, queue_entries, delay, shape, u.half or u.inputs, u.pack),
                              held, k_parts is walks[0], k_parts is walks[-1])
        if u.batch > 1 or u.joined:
            held = None
        _finish(o, u)
        for k in joined[:-1]:
            dots[k].erase()
        joined = []
    for nest in dead:
        nest.erase()
    return module


def _k_walks(u):
    """The K parts of the dot `u` as what it walks all N pairs for in turn: a K pair, or the two of a dual N pair, at a
    time, as the v6e does, so that the first sums need the first rows of A's K alone; the whole of one N pair's."""
    if u.batch > 1 or u.joined or sum(part[1] for part in u.n_parts) == 1:
        return [u.k_parts]
    pairs = [(first + u.regs * (2 if dual else 1) * t, 1, upper, rows, dual, side)
             for first, count, upper, rows, dual, side in u.k_parts for t in range(count)]
    return [[p for p in pairs if p[0] == first] for first in dict.fromkeys(p[0] for p in pairs)]


def _joins(dots, units, facts, joined, i, lanes):
    """Whether dot `i` goes on with the K of the dots `joined`, which come right before it: it adds to the C they do,
    of whole K pairs as they are, and what stands between touches neither C nor their operands. A convolution's taps
    are such dots, and the v6e walks their K as one."""
    first, before, op, u = dots[joined[0]], dots[joined[-1]], dots[i], units[i]
    a, b, c = op.operands[:3]
    k = facts[i].live[1]
    if (before.operation.block != op.operation.block or before.name == FUSED_DOT_OP or facts[i].init is not None
            or c != before.operands[2] or any(_lies(v) != _lies(w) for v, w in zip((a, b), before.operands))
            or facts[i].live != facts[joined[-1]].live or indexing_maps(op) != indexing_maps(before)
            or u.regs < 2 or k % u.regs or k * lanes != u.K or u.batch > 1
            or any(mm.get_k_bound(o) is not None for o in (op, before))
            or any(mxu.buffer_root(v) == mxu.buffer_root(c) for v in (a, b))):
        return False
    return mxu.used_between(c, before.operation, op.operation) is None and all(
        mxu.used_between(v, first.operation, op.operation, writes=True) is None
        for j in joined for v in list(dots[j].operands)[:2])


def _lies(v):
    """How the buffer `v` lies, wherever it starts."""
    ty = ir.MemRefType(v.type)
    return list(ty.shape), strides_and_offset(v)[0], ty.element_type


def _join(u, units, live, arrays):
    """Makes `u`, the last of `units`, the stream of them all: their K tiles one after another (_dot_of), each pair a
    part of its own, as where its operands lie is its dot's."""
    n_live, k_live = live
    u.joined, u.joined_tiles, u.zero_c = units, k_live, units[0].zero_c
    for of in units:
        of.half = 0
    u.n_parts, k_parts = _spread(_pairs(n_live, u.lanes, u.lanes, u.regs),
                                 _pairs(k_live * len(units), u.lanes, u.lanes, u.regs), u.regs, arrays)
    u.k_parts = [(first + u.regs * (2 if dual else 1) * t, 1, upper, rows, dual, side)
                 for first, pairs, upper, rows, dual, side in k_parts for t in range(pairs)]


def _dot_of(u, k_tile):
    """The unit of the dot that K tile `k_tile` of `u`'s stream is of, and that tile's index in it."""
    if not u.joined:
        return u, k_tile
    k, tile = divmod(linear(k_tile, {})[1], u.joined_tiles)
    return u.joined[k], const_index(tile)


def _walk_batch(u, ip):
    """`ip`, or for a batched dot of several N tiles the point inside a loop over its batch, where the bases of A, B
    and C are the trip's rows of each (u.a_base, u.b_base, u.c_base)."""
    if u.batch == 1 or u.a_rows:
        return ip
    iv, inner = build_trip_loop(ip, u.batch)
    with inner:
        u.a_base, u.b_base, u.c_base = (_stepped(base, iv, n) for base, n in (
            (u.a_base, u.M // u.pack), (u.b_base, u.K // u.wt.pack), (u.c_base, u.M)))
    u.wt.b_base = u.b_base
    return inner


# What step 2 decides of a dot: its _zero_init proof (or None), the (N, K) lane tiles it computes,
# and whether it follows the dot before with the same weights (_follows).
_Facts = namedtuple("_Facts", "init live follows")


def _facts(op, before, lanes, vlen, grid):
    """_Facts of the dot `op`, `before` the matmul before it in program order, or None."""
    from ....support.indexing_maps import MATMUL_K, MATMUL_N, matmul_axis
    A, B = op.operands[0], op.operands[1]
    known = mxu.program_ids(op, grid)
    reach = (mxu.data_reach(op, A, matmul_axis(op, 0, MATMUL_K), known),
             mxu.data_reach(op, B, matmul_axis(op, 1, MATMUL_K), known),
             mxu.data_reach(op, B, matmul_axis(op, 1, MATMUL_N), known))
    return _Facts(_zero_init(op, lanes, vlen), _live_tiles(op, lanes, reach, known),
                  before is not None and _follows(before, op))


def _peel_first_trips(module):
    """Every scf.for whose body holds a matmul that carries C from trip to trip (_carries), of
    constant bounds and no loop-carried values, with its first trip taken out of it, an inner loop
    before the one around it (a loop of one more trip goes, and what it holds with it): a kernel that
    walks K in blocks (Inductor's mm template, acc += dot over K) then has a dot before the loop, which
    takes a C its fill proves zero as it is, and the fill goes; its K offset is a constant, so how far its
    operands' data reaches is known (_live_tiles). The trips after stay a loop. Each buffer allocated under the
    loop stays one: its alloc goes ahead of them all."""
    from mlir.dialects import arith
    from ....support.ir_utils import loop_bounds, trip_count, walk
    loops = [o for o in walk(module.operation) if o.name == "scf.for"
             and any(_carries(x.operation) for x in o.regions[0].blocks[0].operations)]
    for loop in reversed(loops):
        trips = trip_count(loop)
        if trips is None or trips < 2 or len(loop.results) or len(loop.operands) > 3:
            continue
        lb, _, step = loop_bounds(loop)
        for buffer in [r for o in walk(loop) for r in o.results if is_a_scratchpad_alloc(r)]:
            allocate_in(buffer, loop.block)
        _clone_trip(loop, lb, ir.InsertionPoint(loop))
        if trips == 2:
            _clone_trip(loop, lb + step, ir.InsertionPoint(loop))
            loop.erase()
            continue
        # The trips after, as a loop from 0 (the TOG's sample takes a loop's first trip to start
        # at 0) that adds the first of them to its induction variable.
        ty = loop.operands[0].type
        with ir.InsertionPoint(loop), loop.location:
            zero = arith.ConstantOp(ty, ir.IntegerAttr.get(ty, 0)).result
            hi = arith.ConstantOp(ty, ir.IntegerAttr.get(ty, (trips - 1) * step)).result
        loop.operands[0] = zero
        loop.operands[1] = hi
        block = loop.regions[0].blocks[0]
        iv = block.arguments[0]
        with ir.InsertionPoint(block.operations[0]), loop.location:
            off = arith.ConstantOp(ty, ir.IntegerAttr.get(ty, lb + step)).result
            at = arith.AddIOp(iv, off)
        for x in [o.operation for o in block.operations]:
            for y in [x] + walk(x):
                if y == at.operation:
                    continue
                for k, v in enumerate(list(y.operands)):
                    if v == iv:
                        y.operands[k] = at.result


def _carries(op):
    """Whether `op` is a matmul whose C one trip of its loop hands to the next: nothing in the loop
    body before it writes C (a loop that fills its C each trip, as one over N windows does, has
    nothing to take apart)."""
    return op.name in mm.MATMUL_OPS and mxu.last_writer(op, op.operands[2]) is None


def _clone_trip(loop, value, ip):
    """The body of `loop` once at `ip`, its induction variable the constant `value`."""
    from mlir.dialects import arith
    from ....support.ir_utils import clone_ops
    block = loop.regions[0].blocks[0]
    iv = block.arguments[0]
    with ip, loop.location:
        at = arith.ConstantOp(iv.type, ir.IntegerAttr.get(iv.type, value)).result
    clone_ops([x.operation for x in block.operations][:-1], {iv: at}, ip)   # not the scf.yield


def _live_tiles(op, lanes, reach, known):
    """(N tiles, K tiles) the dot has to compute, of `reach` = how far A's and B's data reach
    along K and B's along N (mxu.data_reach). A K tile where A or B holds only its load's zeros
    adds nothing to any sum. An N tile where B holds only zeros computes zeros, and it is left out
    when nothing reads C there: C, and whatever an elementwise loop moves it to (the epilogue
    among them), is read past the dot only by stores bounded to the same columns."""
    from ....support.indexing_maps import MATMUL_N, matmul_axis
    _, N, K = mm.get_mnk(op)
    n_tiles, k_tiles = -(-N // lanes), -(-K // lanes)
    k_live = min([k_tiles] + [max(1, -(-d // lanes)) for d in reach[:2] if d is not None])
    n_live = n_tiles
    if op.name != FUSED_DOT_OP and reach[2] is not None and max(1, -(-reach[2] // lanes)) < n_tiles:
        want = max(1, -(-reach[2] // lanes))
        if mxu.read_only_within(op, op.operands[2], matmul_axis(op, 2, MATMUL_N), want * lanes,
                                known):
            n_live = want
    return n_live, k_live


def _fills_past_live(op, k_live, lanes):
    """The fills of A's K tiles past the `k_live` the dot computes (_live_tiles), which nothing reads."""
    A = op.operands[0]
    if k_live >= -(-mm.get_mnk(op)[2] // lanes) or mxu.buffer_root(A) == mxu.buffer_root(op.operands[1]):
        return []
    strides, offset = bank_layout(A)
    return mxu.unread_stores(op, A, offset + k_live * strides[0])


def _follows(before, op):
    """Whether `op` runs straight after the dot `before` with the same weights: the next matmul of
    its block, B the same buffer, and nothing between that writes it. The unit then still holds
    the panel `before` staged last, and a first panel of `op` that is that one is not staged
    again."""
    if before.operation.block != op.operation.block or "batch_matmul" in (array_kind(before), array_kind(op)):
        return False
    a, b = before.operands[1], op.operands[1]
    if mxu.buffer_root(a) != mxu.buffer_root(b) or a.type != b.type or mm.get_k_bound(before) != mm.get_k_bound(op):
        return False
    if a != b and view_of_slot(a) is not None:
        return False
    return mxu.used_between(b, before.operation, op.operation, writes=True) is None


def _read_after(op, buf, zeroed):
    """Whether an op after `op` -- later in its block, then in each block around it, a loop around
    it too (its next trip) -- reads `buf`'s buffer, but the dots `zeroed`, which add to a zero that is filled in
    ahead of each. Nothing does past the end of the block that allocates it."""
    from ....support.ir_utils import producer, reads_through_this_operand, walk
    root = mxu.buffer_root(buf)
    scope = producer(root).block if isinstance(root, ir.Value) and is_a_scratchpad_alloc(root) else None

    def reads(o):
        for x in [o] + [y for y in walk(o) if y != o]:
            for k, v in enumerate(list(x.operands)):
                if isinstance(v.type, ir.MemRefType) and mxu.buffer_root(v) == root \
                        and reads_through_this_operand(x, mxu._Use(k)) and not (k == 2 and x in zeroed):
                    return True
        return False
    o = op.operation
    while o is not None and o.name != "func.func":
        ops = [x.operation for x in o.block.operations]
        at = next(i for i, x in enumerate(ops) if x == o)
        if any(reads(x) for x in ops[at + 1:]):
            return True
        if o.block == scope:
            return False
        o = mxu._parent(o)
        o = o.operation if o is not None and hasattr(o, "operation") else o
        if o is not None and o.name in ("scf.for", "scf.while", "affine.for") and reads(o):
            return True
    return False


def _zero_init(op, lanes, vlen):
    """mxu's proof that C holds zero over every element the pops touch -- here all of C: its last writer
    in the block is a zero-splat store nest over them. None otherwise. pytorchsim-bufferize fills a zero C
    again before each dot that takes it, so none is copied in."""
    C = op.operands[2]
    if array_kind(op) == "batch_matmul" or (any(mxu.buffer_root(v) == mxu.buffer_root(C) for v in op.operands[:2])
            or not mxu.is_plain(C)):
        return None
    pack = _operand(op, 0)[1]
    if not pack:
        return None
    words = vlen // 32
    rows = words * pack
    M, N, K = mm.get_mnk(op)
    if M % rows:
        return None
    runs = mxu.runs_of([n * M + m * rows + i for n in range(-(-N // lanes))
                      for m in range(M // rows) for i in range(0, rows, words)], words)
    if runs is None:
        return None
    writer = mxu.last_writer(op.operation, C)
    if writer is None:
        return None
    filled = mxu.store_nest(writer, C)
    if filled is None or not mxu.covers(filled, runs):
        return None
    return mxu.ZeroInit(op.operation, C, runs, (writer, filled))


def _operand(op, i):
    """(format, rows a word, element) of dot operand `i` (0 A, 1 B) as the unit takes it: an 8-bit float by the
    format tpu-legalize-float-types named it (FP8_OPERAND_ATTRS, four a word, E5M2 with its rd bit), int8 four, bf16
    two, f32 two (pushed as bf16, _words); (0, 0, element) for a type the unit has no format for."""
    elt = ir.MemRefType(op.operands[i].type).element_type
    if FP8_OPERAND_ATTRS[i] in op.attributes:
        e5m2 = ir.StringAttr(op.attributes[FP8_OPERAND_ATTRS[i]]).value == "e5m2"
        return (FORMAT_E5M2 if e5m2 else FORMAT_E4M3), ROWS_A_WORD[FORMAT_E4M3], elt
    if isinstance(elt, (ir.BF16Type, ir.F32Type)):
        return FORMAT_BF16, ROWS_A_WORD[FORMAT_BF16], elt
    if _is_int8(elt):
        return FORMAT_INT8, ROWS_A_WORD[FORMAT_INT8], elt
    return 0, 0, elt


def _is_int8(elt):
    return isinstance(elt, ir.IntegerType) and elem_bits(elt) == 8


class OneRowRefused(mm.ArrayRefusal, Refusal):
    """One row of A: a vector op, not one for the matrix unit."""
    reason = Reason.MATRIX_UNIT_ONE_ROW


class NoMatrixFormat(NotImplementedError, Refusal):
    """An element type the matrix unit has no word format for."""
    reason = Reason.MATRIX_UNIT_NO_FORMAT


def _refuse(op, M, K, rows, pack, queue, elt, acc_elt):
    """A dot the unit cannot take: one row of A (M = 1, a vector op, not a matrix one), a row of A that
    ends inside a word, or queues of `queue` rows that hold less than one input."""
    if not pack:
        raise mm.ArrayRefusal(
            f"the matrix unit takes words of two bf16 (of f32 rounded to them), or four int8 or 8-bit floats, "
            f"not {elt}: {op}")
    if elem_bits(acc_elt) != 32:
        raise mm.ArrayRefusal(f"the matrix unit pops f32 or int32, and C is {acc_elt}: {op}")
    if M == 1:
        raise OneRowRefused(
            f"matmul M=1 K={K}: one row of A times B is a vector op, not one for the matrix unit: {op}")
    for d, name in ((M, "M"), (K, "K")):
        if d % pack:
            raise mm.ArrayRefusal(
                f"matmul {name}={d} rows of {elt} end inside a word of {pack}, so its tiles "
                f"start inside one: {op}")
    if queue < rows:
        raise mm.ArrayRefusal(
            f"the matrix unit's queues hold {queue} rows, less than one input of {rows}: {op}")


def _tail(d, tile):
    """The rows of the last tile of `d`: `tile` when `d` is whole tiles."""
    return (d - 1) % tile + 1


def _refuse_formats(op, acc_elt):
    """Operands the unit has no format for: its words are four int8, four 8-bit floats or two bf16 (formats 1 to 3),
    one per push, A's and B's of one format but bf16 inputs under 8-bit float weights (the v6e's vmatpush3), f32
    pushed as bf16; its pops, int32 of an int8 dot and f32 of the rest, are added into C."""
    (fa, _, elt), (fb, _, b_elt) = _operand(op, 0), _operand(op, 1)
    fp8 = (FORMAT_E4M3, FORMAT_E5M2)
    if not fa or not fb:
        raise NoMatrixFormat(
            f"a matmul of {elt} and {b_elt} has no format on the matrix unit: its words are four int8, four fp8 or "
            f"two bf16 (Coprocessor examples/tpu/mxu.hpp, formats 1 to 3), f32 pushed as bf16: {op}")
    if not (elt == b_elt or (fa in fp8 and fb in fp8) or (isinstance(elt, ir.BF16Type) and fb in fp8)):
        raise NotImplementedError(
            f"matmul operands A ({elt}) and B ({b_elt}) have different element types the unit has no push of: only "
            f"bf16 inputs under 8-bit float weights are: {op}")
    if isinstance(acc_elt, ir.BF16Type):
        raise NotImplementedError(
            f"a bf16 accumulator ({acc_elt}): the pop is added into C, and bf16 arithmetic "
            f"has no instruction on this machine; accumulate in f32")
    if fa == FORMAT_INT8:
        if not (isinstance(acc_elt, ir.IntegerType) and elem_bits(acc_elt) == 32):
            raise NoMatrixFormat(f"an int8 matmul sums into the int32 the matrix unit pops, not {acc_elt}")
        return
    if isinstance(acc_elt, ir.IntegerType):
        raise NoMatrixFormat(
            f"integer matmul ({acc_elt}) has no path to the matrix unit: its one integer word is four "
            f"int8 (Coprocessor examples/tpu/mxu.hpp, format 1), summed as int32")


def _batch_of(op, M, K, pack):
    """The batch a dot walks (1 for a matrix): its operands, read as [lane tile, batch, minor] with the minor axis
    the whole of M (of K for B), are laid out so each batch's rows are M (K) long, one step further than the last's."""
    from ....support.bank_layout import bank_strides
    from ....support.indexing_maps import MATMUL_BATCH, matmul_axis
    if array_kind(op) != "batch_matmul":
        return 1
    nb = ir.MemRefType(op.operands[0].type).shape[matmul_axis(op, 0, MATMUL_BATCH)]
    for v, minor in zip(op.operands, (M, K, M)):
        shape = list(ir.MemRefType(v.type).shape)
        if len(shape) != 3 or shape[1] != nb or shape[2] != minor or list(bank_strides(v)) != [nb * minor, minor, 1]:
            raise mm.ArrayRefusal(f"a batched pytorchsim.dot whose operands are not laid out [lanes, batch, rows] "
                                  f"with each row {minor} long: {op}")
    return nb


def _prepare(op, lanes, vlen, queue, facts, regs, arrays=1, singles=False, zeroed=()):
    """The _Unit `op`'s stream is built from (_build_dot), an input and a pop `vlen` bits wide in a lane.
    Short dimensions take the whole last tile, as the v6e pads; lane tiles past the operands' data
    (facts.live) are not computed. `singles`: the unit takes them."""
    from mlir.dialects import arith

    A, B, C = op.operands[0], op.operands[1], op.operands[2]
    acc_elt = ir.MemRefType(C.type).element_type
    (fmt, pack, elt), (fmt_b, pack_b, b_elt) = _operand(op, 0), _operand(op, 1)
    M, N, K = mm.get_mnk(op)
    _refuse_formats(op, acc_elt)
    words = vlen // 32
    rows = words * pack
    _refuse(op, M, K, rows, pack, queue, elt, acc_elt)
    bt = _transposed_weights(op)
    if (N if bt else K) % pack_b:
        raise mm.ArrayRefusal(f"matmul {'N' if bt else 'K'}={N if bt else K} rows of {b_elt} end inside a word of "
                              f"{pack_b}, so its tiles start inside one: {op}")
    if bt and (N % lanes and N > lanes or mm.get_k_bound(op) is not None or array_kind(op) == "batch_matmul"):
        raise mm.ArrayRefusal(f"transposed weights the transposed push cannot take: N={N} past one tile and no "
                              f"multiple of {lanes} lanes, a k_bound on K riding the lanes, or a batch: {op}")
    if mm.get_k_bound(op) is not None and array_kind(op) == "batch_matmul":
        raise mm.ArrayRefusal(f"a batched dot with a k_bound: {op}")

    i32 = ir.IntegerType.get_signless(32)
    word_ty = ir.VectorType.get([words], i32)
    inputs = -(-M // rows)
    n_tiles, k_tiles = -(-N // lanes), -(-K // lanes)
    n_live, k_live = facts.live
    a_step, b_step = bank_strides(A)[0], bank_strides(B)[0]
    # The last K tile computed is short only when it is K's own last tile.
    k_rows = _tail(K, lanes) if k_live == k_tiles else lanes
    u = _Unit(lanes=lanes, regs=regs, words=words, rows=rows, pack=pack, fmt=fmt, M=M, K=K, N=N, bt=bt,
              k_step=(b_step if bt else lanes) // pack_b, word=word_ty,
              acc=ir.VectorType.get([words], acc_elt), inputs=inputs,
              last_rows=_tail(M, rows), k_rows=k_rows, live=None, batch=_batch_of(op, M, K, pack),
              a_base=None, b_base=None, c_base=None, k_bound=None, a_rows=0, a_runs=_runs_of(A, rows, pack),
              joined=None)
    u.singles = singles and isinstance(elt, ir.F32Type)
    if u.batch == 1:
        u.a_ext, u.b_ext, u.c_ext = a_step // pack, b_step // pack_b, M
    else:
        u.a_ext, u.b_ext, u.c_ext = (u.batch * M // pack, u.batch * K // pack_b, u.batch * M)
        # Matrices of one N tile lie as the N tiles of one dot do, but that each has an A of its own: one stream.
        if n_tiles == 1:
            u.b_ext, u.c_ext, u.a_rows = K // pack_b, M, M // pack
    ip = ir.InsertionPoint(op)
    with ip:
        u.rvl = arith.ConstantOp(ir.IntegerType.get_signless(64), a64(words)).result
        u.zero = arith.ConstantOp(word_ty, ir.DenseElementsAttr.get_splat(
            word_ty, ir.IntegerAttr.get(i32, 0))).result
        (u.a, u.a_base), (u.b, u.b_base) = bank_and_base(A, lanes, pack), bank_and_base(B, lanes, pack_b)
        u.a_first, u.c = u.a_base, bank_view(C, lanes)
        u.a, u.b = (x if isinstance(e, ir.F32Type) else lib_pack.pack(x, op)
                    for x, e in ((u.a, elt), (u.b, b_elt)))
        u.word_pad = zero_of(i32)
        u.acc_pad = zero_of(acc_elt)
        if u.k_rows < lanes:
            u.live = _live_lanes(word_ty, u.k_rows)
        if mm.get_k_bound(op) is not None:
            u.k_bound = arith.IndexCastOp(ir.IndexType.get(), mm.get_k_bound(op)).result
        u.wt = _weights_unit(u, fmt_b, pack_b, lanes, vlen, N if bt else K)
        if u.k_bound is not None:
            _bound_rows(u.wt)

    # Lane tiles go to the array in pairs; an odd last N tile goes with zeros for its upper columns,
    # an odd last K tile stages the first half of the depth alone. The dot's inputs are one stream
    # over every (N pair, K pair) in turn: the input `lag` behind the one pushed is popped before
    # the push, weights change while results are on their way, and what is left is popped at the
    # end -- the unit's delay is waited out once a dot. Which pair a pop's rows are of, so which
    # columns of C they go to, whether C is read under them and whether the epilogue runs on them,
    # is settled here, pair by pair, and the loops are cut where it changes: no input tests it at
    # run time.
    n_pairs = [(0, u.batch, False, lanes)] if u.a_rows else _pairs(n_live, lanes, lanes, regs)
    n_parts, k_parts = _spread(n_pairs, _pairs(k_live, u.k_rows, lanes, regs), regs, arrays)
    pairs_total = sum(part[1] for part in k_parts)
    u.zero_c = facts.init is not None
    u.body = None
    if op.name == FUSED_DOT_OP:
        with ip:
            u.body = FusedBody(op, lanes, rows, word_ty)
    # The product's last write to C is left out when nothing after the dot reads C: its body takes it at the pops.
    u.c_read_after = u.body is None or _read_after(op, C, zeroed)
    u.n_parts, u.k_parts = n_parts, k_parts
    # A dot of one panel leaves an array idle: both take the panel, array 1 the second half of the inputs.
    u.half = 0
    if (arrays > 1 and inputs > 1 and pairs_total == 1
            and (u.a_rows or sum(part[1] for part in n_parts) == 1) and not n_parts[0][4] and not k_parts[0][4]):
        u.half = -(-inputs // 2)
    # The body's rows the pops are in (fused_body.Row), by in-lane row: opened before a pair's first
    # last pops, closed after its last.
    u.open = {}
    return u


def _runs_of(A, rows, pack):
    """(registers of `rows` rows in a run, words between two runs) of an A whose rows are runs a pitch apart, one axis
    for the runs and one for a run's rows; None for one whose rows are one run."""
    shape = list(ir.MemRefType(A.type).shape)
    if len(shape) != 3 or bank_strides(A)[1] == shape[2]:
        return None
    return shape[2] // rows, (bank_strides(A)[1] - shape[2]) // pack


def _weights_unit(u, fmt_b, pack_b, lanes, vlen, depth):
    """`u` as the weights' pushes see it: a push of the rows one register holds (a power of two no more than B's `depth`
    and the lanes), whatever the inputs', in B's own words -- four a word for 8-bit float weights under bf16 inputs."""
    from mlir.dialects import arith
    register = vlen // 32 * pack_b
    cap = min(register, lanes, depth)
    rows = 1 << (cap.bit_length() - 1) if cap >= pack_b else min(u.rows, register)
    i32 = ir.IntegerType.get_signless(32)
    words = rows // pack_b
    word = ir.VectorType.get([words], i32)
    w = _Unit(**dict(u.__dict__))
    w.pack, w.words, w.word, w.fmt, w.rows = pack_b, words, word, fmt_b, rows
    if (pack_b, rows) != (u.pack, u.rows):
        w.rvl = arith.ConstantOp(ir.IntegerType.get_signless(64), a64(words)).result
        w.zero = arith.ConstantOp(word, ir.DenseElementsAttr.get_splat(word, ir.IntegerAttr.get(i32, 0))).result
    w.live = _live_lanes(word, u.k_rows) if u.bt and u.k_rows < lanes else None
    return w


def _transposed_weights(op):
    """Whether the dot's B is laid with K on the lanes ([K, N], the anchor's choice for a B that is a transposed
    tile): the unit takes it pushed transposed (vmatpush.xpose)."""
    from ....support.indexing_maps import MATMUL_K, matmul_axis
    return matmul_axis(op, 1, MATMUL_K) == 0


def _finish(op, u):
    """`op` gone once its stream is built, its body run at its pops."""
    if u.open:
        raise RuntimeError(f"{NAME}: the body's rows {sorted(u.open)} were never closed")
    op.erase()


def _stepped(base, k, n):
    """The word `k` (an index value) times `n` past `base`, None for 0."""
    from mlir.dialects import arith
    at = arith.MulIOp(k, const_index(n)).result
    return at if base is None else arith.AddIOp(base, at).result


def _lag(lanes, rows, queue, delay, shape, inputs, rate):
    """Inputs pushed before the first pop: a panel's `inputs` as far as the R queues hold them, and never
    fewer than the delay line at an input's cycles (its `rows` at `rate` a cycle) plus two -- a pop then
    finds its rows made, and the core's work at the pops does not hold up the inputs behind them. An
    unstated `delay` is width + depth - 1, as the model's (examples/tpu/mxu.hpp)."""
    regs = shape.registers
    delay = 2 * regs * lanes - 1 if delay is None else delay
    cycles = -(-rows // rate)
    by_delay = -(-(delay + cycles) // cycles) + 1
    held = regs * queue // rows
    return max(1, min(max(by_delay, inputs), held))


# A pop before an input: the rows of input `row` of the N pair `back` before this one, `first` when
# that is the first K pair of its N pair (C holds nothing yet), `last` when the last (the sum is done);
# `side`: the one of a dual N pair the rows are of, None for all of it.
_Pop = namedtuple("_Pop", "row back first last dual side")


def _build_dot(u, ip, n_parts, k_parts, inputs, lag, held=None, starts=True, ends=True):
    """The stream of the dot `u`: per (N pair, K pair) a panel, then its inputs, popped `lag` positions behind; then
    the drain, each N pair code of its own. `held` is the panel the dot before left staged (_follows), not staged
    again; the panel left staged is returned. `starts`, `ends`."""
    pt = sum(part[1] for part in k_parts)
    last_k = pt - 1
    n_step = 1 if u.a_rows else u.regs
    n_groups = [(first + n_step * (2 if dual else 1) * t, upper, dual)
                for first, pairs, upper, _, dual in n_parts for t in range(pairs)]
    n_count = len(n_groups)
    total = n_count * pt * inputs
    lag = min(total, lag)

    def n_tile_of(i):
        return n_groups[i][0]

    def n_upper_of(i):
        return n_groups[i][1]

    def n_dual_of(i):
        return n_groups[i][2]

    def short(v):
        if u.half:
            return tuple(live for _, _, live in _halves(u, v))
        return u.short(v)

    k_pairs = [(first + u.regs * (2 if dual else 1) * t, upper, rows, dual)
               for first, pairs, upper, rows, dual, _ in k_parts for t in range(pairs)]
    sides = [part[5] for part in k_parts for _ in range(part[1])]

    def n_of(i, side):
        """(tiles past N pair `i`'s own, whether it has an upper one, whether it is dual) of its `side`."""
        return (side or 0) * u.regs, n_upper_of(i), n_dual_of(i) and side is None

    def staged(i, q):
        """What K pair `q` of N pair `i` stages: its tiles, their rows, its format and which way B is laid."""
        past, upper, dual = n_of(i, sides[q])
        return (n_tile_of(i) + past, upper, dual) + k_pairs[q] + (u.fmt, u.K, bool(u.half), u.bt)
    reuse = held is not None and held == staged(0, 0)

    def is_first(q):
        """Whether K pair `q` is the first whose rows its columns of C take."""
        return starts and (q == 0 or sides[q] is not None and q == sides.index(sides[q]))

    def is_last(q):
        """Whether K pair `q` is the last of the dot."""
        return ends and q == last_k

    def plan(i, q):
        """The inputs of K pair `q` of N pair `i` as segments (v_lo, v_hi, pop): before input v,
        nothing, or the rows of input `pop.row + v - v_lo` of the pair the pop is of. A short last
        input is a segment of its own."""
        segments = []
        for v in range(inputs):
            p = (i * pt + q) * inputs + v
            if p < lag:
                key, pop = (None, short(v)), None
            else:
                b = p - lag
                n_b, k_b = divmod(b // inputs, pt)
                key = (i - n_b, k_b, short(v), short(b % inputs))
                pop = _Pop(b % inputs, i - n_b, is_first(k_b),
                           is_last(k_b), k_pairs[k_b][3], sides[k_b])
            if segments and segments[-1][2] == key:
                segments[-1][1] = v + 1
            else:
                segments.append([v, v + 1, key, pop])
        return tuple((lo, hi, pop) for lo, hi, _, pop in segments)

    def close_pair(at, pair):
        """The epilogue's rows of N pair `pair` closed at `at`, its last pops behind it."""
        for _, off in _n_offsets(u, n_dual_of(pair)):
            _close_rows(u, at, n_tile_of(pair) + off, n_upper_of(pair))

    def ahead_of(q, n_tile, n_upper, n_index):
        """The panel staged under the inputs of K pair `q`, past its part's last pair: the
        stream's next, as (N tile, upper, N dual, K tile, upper, rows, K dual), or None at the dot's end."""
        if q + 1 < pt:
            past, upper, dual = n_of(n_index, sides[q + 1])
            return (_plus(n_tile, past), upper, dual) + k_pairs[q + 1]
        if n_index + 1 < n_count:
            past, upper, dual = n_of(n_index + 1, sides[0])
            return (n_tile_of(n_index + 1) + past, upper, dual) + k_pairs[0]
        return None

    def epilogue_at(i, q):
        """Whether K pair `q` of N pair `i` pops an N pair's last K pair, the epilogue run at those
        pops: its inputs carry the epilogue's work, and its next panel is staged as a whole after
        them, not among them."""
        return (u.body is not None
                and any(pop is not None and pop.last for _, _, pop in plan(i, q)))

    def staged_by_before(i, q, n_index):
        """Whether the pair before K pair `q` of N pair `i` in the stream staged its panel."""
        if q > 0:
            return not epilogue_at(i, q - 1)
        return n_index > 0 and not epilogue_at(i - 1, pt - 1)

    def build_n(n_ip, i, n_first, n_upper, n_index, step=None):
        """The K pairs of N pair `i`, numbered `n_index`. A loop of K pairs stages each next one; a part's
        last pair is emitted on its own, as what it stages is another part's, another N pair's or none.
        With `step`, `n_first` is the index value of a loop over N pairs `step` tiles apart (_n_runs), and
        a pop's tile and the panel staged ahead are reckoned from it."""
        from mlir.dialects import arith

        def target(pop):
            past, upper, dual = n_of(n_index - pop.back, pop.side)
            if step is None:
                return const_index(n_tile_of(n_index - pop.back) + past), upper, dual
            at = n_first if not pop.back else arith.SubIOp(n_first, const_index(pop.back * step)).result
            return _plus(at, past), upper, dual

        def tile_at(pop):
            """The N tile `pop` is of, whether it has an upper one and whether it is dual."""
            past, upper, dual = n_of(n_index - pop.back, pop.side)
            return n_tile_of(n_index - pop.back) + past, upper, dual

        def finished(at, dn):
            close_pair(at, n_index - dn)
        before = 0
        for k_first, part_pairs, k_upper, k_rows, dual, side in k_parts:
            past, _, n_dual = n_of(n_index, side)
            with n_ip:
                n_tile = _plus(n_first, past)
            kstep = u.regs * (2 if dual else 1)
            q = before
            end = before + part_pairs
            while q < end:
                pl, hi = plan(i, q), q + 1
                kept = reuse and n_index == 0 and q == 0    # its panel is in the unit already
                staged_before = staged_by_before(i, q, n_index)
                apart = epilogue_at(i, q)
                # A loop's trips share one body: a pair whose panel the one before staged is not
                # looped with one that stages its own.
                while (not kept and not apart and q + 1 < end and hi + 1 < end
                       and plan(i, hi) == pl and staged_by_before(i, hi, n_index) == staged_before):
                    hi += 1
                if hi - q > 1 and u.body is not None and any(pop is not None and pop.last for _, _, pop in pl):
                    raise RuntimeError(f"{NAME}: an epilogue's pops in a loop over K pairs")
                k_ip, k_tile = _trip_loop(n_ip, k_first + kstep * (q - before), hi - q, kstep)
                if apart:
                    ahead = None
                elif q + 1 < end:
                    with k_ip:
                        ahead = (n_tile, n_upper, n_dual, arith.AddIOp(k_tile, const_index(kstep)).result,
                                 k_upper, k_rows, dual)
                else:
                    with k_ip:
                        ahead = ahead_of(q, n_first, n_upper, n_index)
                    if step is not None and ahead is not None and q + 1 >= pt:
                        with k_ip:
                            ahead = (_plus(n_first, step + n_of(n_index + 1, sides[0])[0]),) + ahead[1:]
                _build_pair(u, k_ip, n_tile, n_upper, k_tile, k_upper, k_rows, pl, target,
                            tile_at, not kept and not staged_before, finished, ahead,
                            staged_before and not kept,
                            None if step is None else (n_ip.block.arguments[0], step), dual, n_dual)
                q = hi
            before += part_pairs
    def code_of(i):
        """What build_n builds for N pair `i`, its tiles aside: the pairs' plans and stagings, whether a
        pair follows and whether that one has an upper tile (its panel is staged ahead), and the upper
        tiles of the pairs its pops are of; each with whether it is dual."""
        backs = sorted({pop.back for q in range(pt) for _, _, pop in plan(i, q) if pop is not None})
        return (n_upper_of(i), n_dual_of(i), i + 1 < n_count,
                i + 1 < n_count and (n_upper_of(i + 1), n_dual_of(i + 1)),
                tuple((n_upper_of(i - b), n_dual_of(i - b)) for b in backs),
                tuple((plan(i, q), staged_by_before(i, q, i), epilogue_at(i, q)) for q in range(pt)))

    def rows_close_within(i):
        """Whether every epilogue row N pair `i`'s code opens it also closes: the last K pair of each
        N pair its pops end is popped in whole there, so no row is open from one trip to the next."""
        popped = {}
        for q in range(pt):
            for lo, hi, pop in plan(i, q):
                if pop is not None and pop.last:
                    popped.setdefault(pop.back, set()).update(range(pop.row, pop.row + hi - lo))
        return all(rows == set(range(inputs)) for rows in popped.values())

    def steps_evenly(i, step):
        """Whether N pair `i`'s tile, the next one's and those its pops reach are `step` tiles apart."""
        backs = {pop.back for q in range(pt) for _, _, pop in plan(i, q) if pop is not None}
        return (i + 1 >= n_count or n_tile_of(i + 1) - n_tile_of(i) == step) and all(
            n_tile_of(i) - n_tile_of(i - b) == b * step for b in backs)

    # N pairs alike but for their tiles, those tiles a step apart, are one loop: the stream of a wide N
    # tile was otherwise its N pairs' code over again, tens of thousands of instructions in one block
    # that llc's scheduler spent minutes on. A dot with an epilogue loops where each trip closes every row
    # it opens (rows_close_within) and none is open as the loop starts, a row's state being the trace's
    # (u.open), one trip's. The first pair may reuse the panel the dot before left.
    keeps_rows = u.body is not None
    i = 0
    while i < n_count:
        j, step = i + 1, None
        loopable = not keeps_rows or (not u.open and rows_close_within(i))
        if loopable and not (reuse and i == 0) and i + 1 < n_count:
            step = n_tile_of(i + 1) - n_tile_of(i)
            code = code_of(i)
            while j < n_count and code_of(j) == code and steps_evenly(j, step) and steps_evenly(i, step):
                j += 1
        if j - i > 1:
            loop_ip, tile = _trip_loop(ip, n_tile_of(i), j - i, step)
            build_n(loop_ip, i, tile, n_upper_of(i), i, step)
        else:
            build_n(ip, i, const_index_at(ip, n_tile_of(i)), n_upper_of(i), i)
        i = j
    for b_lo, b_hi, (g_b, is_short) in _plan_drain(total, lag, inputs, short):
        n_b, k_b = divmod(g_b, pt)
        past, _, n_dual = n_of(n_b, sides[k_b])
        n_at, offsets = n_tile_of(n_b) + past, _n_offsets(u, n_dual)
        first = is_first(k_b)
        if is_last(k_b):
            for _, off in offsets:
                _open_rows(u, ip, n_at + off, n_upper_of(n_b))
        d_ip, row, close = _pop_loop(ip, b_lo % inputs, b_hi - b_lo, u)
        with d_ip:
            for array, m_off, live in _halves(u, b_lo % inputs):
                _build_pops(u, const_index(n_at), _plus(row, m_off), n_upper_of(n_b), first,
                            is_last(k_b), live, n_at, k_pairs[k_b][3], array)
            for array, off in offsets if not u.half else ():
                _build_pops(u, const_index(n_at + off), row, n_upper_of(n_b), first,
                            is_last(k_b), u.last_rows if is_short else u.rows, n_at + off,
                            k_pairs[k_b][3], array)
        close()
        if is_last(k_b) and b_hi % inputs == 0:
            close_pair(ip, n_b)
    return staged(n_count - 1, last_k)


def _plan_drain(total, lag, inputs, short):
    """What the stream leaves to pop, as runs (b_lo, b_hi, (pair, short)) over the stream's
    positions; a short last input's are a run of their own."""
    out = []
    for b in range(total - lag, total):
        key = (b // inputs, short(b % inputs))
        if out and out[-1][2] == key:
            out[-1][1] = b + 1
        else:
            out.append([b, b + 1, key])
    return [tuple(x) for x in out]


def _build_pair(u, ip, n_tile, n_upper, k_tile, k_upper, k_rows, segments, target, tile_at,
                weights=True, finished=None, ahead=None, staged_rest=False, trip=None, dual=False,
                n_dual=False):
    """A panel (unless `weights` is False, the unit holding it from the dot before or the pair
    before; with `staged_rest`, the pairs the pair before did not stage), then the pair's inputs
    segment by segment behind their pops; `target(pop)` is a pop's N tile, whether it has an
    upper one and whether it is dual, `tile_at(pop)` the same as numbers. The first input latches the panel it
    or the pair before staged (one the unit holds active from the dot before is computed with as it is: a latch
    with no push since the last would take weights of no upper columns, tpu/mxu.hpp); a segment that ends a
    dot's N pair is followed by `finished(ip, back)`. `ahead`, the stream's next panel (_Staging's) or None,
    is staged under these inputs, as the v6e
    pushes the next tile between the vmatmuls of the one in use (_Staging). `trip`: (the variable, the tiles a
    trip goes on by) of the loop over N pairs the pair is in, None outside one (_open_rows). `dual`: the
    pair is two K pairs, the first on array 0 and the next on array 1, popped as one sum; `n_dual`: two N
    pairs, each input pushed to both arrays and each array's rows popped to its own columns."""
    from mlir.dialects import arith
    inputs = u.half or u.inputs
    st = _Staging(u, ahead, inputs) if ahead is not None else None
    if u.a_rows:
        with ip:
            u.a_base = _stepped(u.a_first, n_tile, u.a_rows)

    def row_of(m, m_lo, p_row):
        """The row popped before input `m` (an int, or an index value) of a segment from `m_lo`."""
        if isinstance(m, int):
            return const_index(p_row + m - m_lo)
        if p_row == m_lo:
            return m
        if p_row > m_lo:
            return arith.AddIOp(m, const_index(p_row - m_lo)).result
        return arith.SubIOp(m, const_index(m_lo - p_row)).result

    if weights:
        with ip:
            for array, n, k, upper, rows in _panels(u, n_tile, k_tile, n_dual, dual, k_upper, k_rows):
                _build_weights(u, n, k, n_upper, upper, rows, (0, 1) if u.half else (array,))
    elif staged_rest:
        with ip:
            _Staging(u, (n_tile, n_upper, n_dual, k_tile, k_upper, k_rows, dual), inputs).build_rest()
    with ip:
        feeds = ([(k_tile, (0, 1), k_upper, k_rows)] if n_dual
                 else [(k, (array,), upper, rows)
                       for array, _, k, upper, rows in _panels(u, n_tile, k_tile, False, dual, k_upper, k_rows)])
    for v_lo, v_hi, pop in segments:
        if pop is not None and pop.last:
            p_tile, p_upper, p_dual = tile_at(pop)
            for _, off in _n_offsets(u, p_dual):
                _open_rows(u, ip, p_tile + off, p_upper, trip)
        ends = finished is not None and pop is not None and pop.last and pop.row + (v_hi - v_lo) == inputs
        v = v_lo
        while v < v_hi:
            # Inputs [v, hi) are one loop body: the first input alone, then runs of inputs that
            # stage the same (_Staging.key), then the inputs past the staging.
            staging = st is not None and v < st.end
            hi = v + 1
            if v > 0:
                stop = min(v_hi, st.end) if staging else v_hi
                while hi < stop and (not staging or st.key(hi) == st.key(v)):
                    hi += 1
            at, mv, close = _pop_loop(ip, v, hi - v, u if pop is not None else None)
            if hi - v == 1:
                mv = v
            if pop is not None:
                with at:
                    tile, upper, p_dual = target(pop)
                    row = row_of(mv, v_lo, pop.row)
                    for array, m_off, live in _halves(u, pop.row + v - v_lo):
                        _build_pops(u, tile, _plus(row, m_off), upper, pop.first, pop.last, live,
                                    tile_at(pop)[0], pop.dual, array)
                    for array, off in _n_offsets(u, p_dual) if not u.half else ():
                        _build_pops(u, _plus(tile, off), row, upper, pop.first, pop.last,
                                    u.rows_of(pop.row + v - v_lo), tile_at(pop)[0] + off, pop.dual, array)
            with at:
                for k, _, upper, rows in feeds if u.half else ():
                    for array, m_off, live in _halves(u, v):
                        at_m = const_index(mv + m_off) if isinstance(mv, int) else _plus(mv, m_off)
                        _build_input(u, k, at_m, upper, rows, v == 0 and (weights or staged_rest), live,
                                     (array,))
                for k, arrays, upper, rows in feeds if not u.half else ():
                    _build_input(u, k, const_index(mv) if isinstance(mv, int) else mv,
                                 upper, rows, v == 0 and (weights or staged_rest), u.rows_of(v), arrays)
                if staging:
                    st.build(v, None if hi - v == 1 else (mv, v))
            close()
            v = hi
        if ends:
            finished(ip, pop.back)


class _Staging:
    """How the panel `ahead` is staged under a pair's `inputs` inputs: its P prep/push pairs
    (lanes // rows a half of the depth, the first half then the second, deepest first, as
    _build_weights stages them), one after each input from the first (which latched) on. With
    fewer inputs than pairs the rest is pushed before the next pair's first input (build_rest):
    more after an input keeps their registers live across its pops and spills."""

    def __init__(self, u, ahead, inputs):
        self.u = u
        self.n_tile, self.n_upper, self.n_dual, self.k_tile, self.k_upper, self.k_rows, self.dual = ahead
        self.half = u.lanes // u.wt.rows
        self.depths = [self._sched((upper, rows)) for _, _, _, upper, rows in
                       _panels(u, 0, 0, self.n_dual, self.dual, self.k_upper, self.k_rows)]
        self.P = max((2 if upper else 1) * self.half for upper, _ in self.depths)
        self.end = min(inputs, self.P)

    def _sched(self, depth):
        """What a panel's pairs walk: its depth (upper, rows), or with transposed weights its columns."""
        return (self.n_upper, self.u.lanes) if self.u.bt else depth

    def _pair(self, j, depth):
        """(whether it stages the depth's second half, the row, of its rows how many are B's) of pair j of an
        array whose panel is `depth` (upper, rows) deep, or None past its pairs; transposed, of its columns."""
        u = self.u.wt
        upper, rows = self._sched(depth)
        if j >= (2 if upper else 1) * self.half:
            return None
        h, k = divmod(j, self.half)
        row = h * u.lanes + u.lanes - u.rows - u.rows * k
        return bool(h), row, max(0, min(u.rows, (u.lanes if upper else 0) + rows - row))

    def key(self, m):
        """What input m stages but where: on each array its pair's half and how many of its rows are B's."""
        return tuple(None if p is None else (p[0], p[2]) for p in (self._pair(m, d) for d in self.depths))

    def _k_at(self):
        """((array, the unit of its K pair's dot), N tile, offset of its K pair in the bank, depth) of each array the
        panel goes to."""
        from mlir.dialects import arith
        k_tile = const_index(self.k_tile) if isinstance(self.k_tile, int) else self.k_tile
        n_tile = const_index(self.n_tile) if isinstance(self.n_tile, int) else self.n_tile
        return [((array, u), n, arith.MulIOp(k, const_index(u.k_step)).result, (upper, rows))
                for array, n, k, upper, rows in
                _panels(self.u, n_tile, k_tile, self.n_dual, self.dual, self.k_upper, self.k_rows)
                for u, k in [_dot_of(self.u, k)]]

    def build(self, m, at):
        """The pair after input m, or with `at` = (index value, its value at m) after each input of
        a loop over inputs that stage as m does."""
        from mlir.dialects import arith
        u = self.u
        k_ats = [(array, n_tile, k_at, p, depth) for array, n_tile, k_at, depth in self._k_at()
                 for p in [self._pair(m, depth)] if p is not None]
        off = k_ats[0][3][1] // u.wt.pack
        if at is not None:
            step = u.wt.rows // u.wt.pack
            off = arith.SubIOp(const_index(off + step * at[1]),
                               arith.MulIOp(at[0], const_index(step)).result).result
        for (array, u), n_tile, k_at, (half, _, live), depth in k_ats:
            _push_pair(u, n_tile, k_at, self.n_upper, half, off, live, (0, 1) if u.half else (array,), depth)

    def build_rest(self):
        """The pairs no input staged."""
        k_ats = self._k_at()
        for j in range(self.end, self.P):
            for (array, u), n_tile, k_at, depth in k_ats:
                p = self._pair(j, depth)
                if p is not None:
                    _push_pair(u, n_tile, k_at, self.n_upper, p[0], p[1] // u.wt.pack, p[2],
                               (0, 1) if u.half else (array,), depth)


class _Unit:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def short(self, m):
        """Is input `m` the last and shorter than a register?"""
        return m == self.inputs - 1 and self.last_rows < self.rows

    def rows_of(self, m):
        """The rows of input `m`; only a short one's segment starts at it."""
        return self.last_rows if self.short(m) else self.rows


def const_index_at(ip, v):
    with ip:
        return const_index(v)


def _pairs(tiles, last, lanes, regs):
    """(first tile, trips, whether each trip has an upper tile, rows of each trip's last tile) for groups of
    `regs` tiles, then an odd last tile; a short last group (`last` < `lanes` rows) goes apart."""
    whole, odd = tiles // regs, tiles % regs
    apart = not odd and last < lanes
    out = []
    if whole - apart:
        out.append((0, whole - apart, regs > 1, lanes))
    if apart:
        out.append((tiles - regs, 1, regs > 1, last))
    if odd:
        out.append((tiles - 1, 1, False, last))
    return out


def _split(parts, regs, lone=False):
    """_pairs' parts as (first tile, trips, upper, rows, dual): a part of whole pairs by twos (dual, the first
    on array 0 and the next on array 1) and an odd last pair alone. With `lone`, a last odd pair and the part
    after it go as one: array 1 takes that part's tiles, dual its (upper, rows), as the v6e gives K 384's
    128-deep panel to the other array."""
    out = []
    for first, pairs, upper, rows in parts:
        twos = pairs // 2 if upper and pairs >= 2 else 0
        if twos:
            out.append((first, twos, upper, rows, True))
        if pairs - 2 * twos:
            out.append((first + 2 * regs * twos, pairs - 2 * twos, upper, rows, False))
    if lone and len(out) >= 2 and not out[-2][4] and out[-2][1] == 1 and out[-2][2] and out[-1][1] == 1:
        (first, _, upper, rows, _), (_, _, next_upper, next_rows, _) = out[-2], out[-1]
        out[-2:] = [(first, 1, upper, rows, (next_upper, next_rows))]
    return out


def _spread(n_pairs, k_pairs, regs, arrays):
    """(N parts, K parts) as _split's, each K part with the N pair of a dual one it is for (None: all of it)."""
    def plain(parts):
        return [p + (False,) for p in parts]

    def trips(parts):
        return sum(p[1] for p in parts)

    def whole(parts):
        return [p + (None,) for p in parts]
    if arrays < 2:
        return plain(n_pairs), whole(plain(k_pairs))
    by_n, by_k = _split(n_pairs, regs), _split(k_pairs, regs, lone=True)
    if trips(by_n) * trips(k_pairs) >= trips(n_pairs) * trips(by_k):
        return plain(n_pairs), whole(by_k)
    twos, odd = ([p for p in by_k if bool(p[4]) == dual] for dual in (True, False))
    if twos and odd and all(p[4] for p in by_n) and 2 * trips(twos) + trips(odd) <= trips(k_pairs):
        return by_n, [p + (side,) for side in (0, 1) for p in twos] + whole(odd)
    return by_n, whole(plain(k_pairs))


def _plus(v, d):
    """`v` (an int or an index value) plus `d`."""
    from mlir.dialects import arith
    if not d:
        return v
    return v + d if isinstance(v, int) else arith.AddIOp(v, const_index(d)).result


def _panels(u, n_tile, k_tile, n_dual, k_dual, k_upper, k_rows):
    """(array, N tile, K tile, upper, rows) of each array a pair's panel goes to: array 0 the pair's own, array 1
    the next K tiles (`k_dual`, of the (upper, rows) it holds, else the pair's) or the next N pair (`n_dual`)."""
    if k_dual:
        upper, rows = k_dual if isinstance(k_dual, tuple) else (k_upper, k_rows)
        return [(0, n_tile, k_tile, k_upper, k_rows), (1, n_tile, _plus(k_tile, u.regs), upper, rows)]
    if n_dual:
        return [(0, n_tile, k_tile, k_upper, k_rows), (1, _plus(n_tile, u.regs), k_tile, k_upper, k_rows)]
    return [(0, n_tile, k_tile, k_upper, k_rows)]


def _halves(u, m):
    """(array, inputs its half of the dot starts at, rows) of each array's input at position `m` of a dot split
    over its rows (u.half); none for a dot that is not."""
    return [(a, a * u.half, u.rows_of(m + a * u.half)) for a in (0, 1) if u.half and m + a * u.half < u.inputs]


def _n_offsets(u, n_dual):
    """(array, N tile offset) of each array an N pair's pops come from."""
    return [(0, 0), (1, u.regs)] if n_dual else [(0, 0)]


def _on(op, array, add=False):
    """`op` (a unit op) for `array`, a vpop that also adds the next array's rows with `add`; array 0 unmarked."""
    o = op.operation if hasattr(op, "operation") else op
    if array:
        o.attributes[ARRAY_ATTR] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), array)
    if add:
        o.attributes[ADD_ATTR] = ir.UnitAttr.get()
    return op


def _live_lanes(word_ty, rows):
    """Which lanes hold one of a short last K tile's `rows`, in each element of a `word_ty`."""
    from mlir.dialects import arith, vector
    from ....contract import machine
    from ....dialect.pytorchsim import LaneIdOp
    lane = LaneIdOp(word_ty, machine.VECTORLANE_SIZE).result
    rows = arith.ConstantOp(ir.VectorType(word_ty).element_type, rows).result
    return arith.CmpIOp(arith.CmpIPredicate.ult, lane, vector.BroadcastOp(word_ty, rows).result).result


def _open_rows(u, ip, n_tile, upper, trip=None):
    """The rows of `u`'s epilogue at N tile `n_tile` (and the one above it with `upper`) opened
    at `ip`, those not open yet. With `trip` (the variable of a loop over N pairs, the tiles a trip
    goes on by) `n_tile` is the first trip's, and a row's index is made of the variable by an affine
    map, as the row's own accesses take it."""
    from mlir.dialects import affine
    if u.body is None:
        return
    for n in range(n_tile, n_tile + 1 + upper):
        if n not in u.open:
            with ip:
                at = None
                if trip is not None:
                    iv, step = trip
                    row = ir.AffineMap.get(1, 0, [ir.AffineExpr.get_dim(0) * step + n])
                    at = affine.AffineApplyOp(row, [iv]).result
                u.open[n] = u.body.open_row(n, at)


def _close_rows(u, ip, n_tile, upper):
    """The open rows of `u`'s epilogue at N tile `n_tile` (and the one above it with `upper`)
    closed at `ip`."""
    for n in range(n_tile, n_tile + 1 + upper):
        row = u.open.pop(n, None)
        if row is not None:
            with ip:
                u.body.close_row(row)


def _pop_loop(ip, first, trips, u):
    """_trip_loop at step 1 for a run of `u`'s pops (u None: none), the loop carrying the running
    reductions of `u`'s open rows from trip to trip; the third value, called once the body is
    built, ends the loop with them and has the rows take its results."""
    from mlir.dialects import affine, arith
    rows = [] if u is None else [r for r in u.open.values() if r.accs]
    if trips == 1 or not rows:
        inner, v = _trip_loop(ip, first, trips, 1)
        return inner, v, lambda: None
    with ip:
        lp = affine.AffineForOp(0, trips, 1, iter_args=[a for r in rows for a in r.accs])
    _set_accs(rows, lp.inner_iter_args)
    inner = ir.InsertionPoint(lp.body)
    with inner:
        v = lp.induction_variable
        v = v if first == 0 else arith.AddIOp(v, const_index(first)).result

    def close():
        with ir.InsertionPoint(lp.body):
            affine.AffineYieldOp([a for r in rows for a in r.accs])
        _set_accs(rows, lp.results)
    return inner, v, close


def _set_accs(rows, values):
    """The partial reductions of `rows` in turn made `values`."""
    values = iter(values)
    for r in rows:
        r.accs = [next(values) for _ in r.accs]


def _trip_loop(ip, first, trips, step):
    """A loop over the values first, first + step, ... `trips` times: (the point inside, the value
    as an index). One trip is no loop and the value a constant."""
    from mlir.dialects import arith
    if trips == 1:
        return ip, const_index_at(ip, first)
    iv, inner = build_trip_loop(ip, trips)
    with inner:
        v = iv if step == 1 else arith.MulIOp(iv, const_index(step)).result
        return inner, (v if first == 0 else arith.AddIOp(v, const_index(first)).result)


def _at(tile, upper, size, inner, span, at, base=None):
    """[0, (tile + upper) * size + inner * span + at (+ base)], the in-bank offset of one register."""
    from mlir.dialects import arith
    if upper:
        tile = arith.AddIOp(tile, const_index(1)).result
    flat = arith.MulIOp(tile, const_index(size)).result
    if inner is not None:
        flat = arith.AddIOp(flat, arith.MulIOp(inner, const_index(span)).result).result
    at = const_index(at) if isinstance(at, int) else at
    return [const_index(0), arith.AddIOp(flat, at if base is None else arith.AddIOp(at, base).result).result]


def _words(u, bank, at, rows=None):
    """One register of the operand at `at` -- an offset in words -- as the words the unit takes: of `rows` < a
    register's, one read of the register's width from a view that ends where those rows do, so the rest read as
    zeros. An f32 operand's rows are read as f32 and rounded to bf16 (to nearest even), two a word, as the v6e runs an
    f32 dot at its default precision; the sum stays f32."""
    from mlir.dialects import arith, vector
    rows = u.rows if rows is None else rows
    if rows == 0:
        return u.zero
    elt = ir.MemRefType(bank.type).element_type
    if not isinstance(elt, ir.F32Type):
        n = rows // u.pack
        view = bank if n == u.words else _extent(bank, at, n)
        return transfer_read(u.word, view, at if n == u.words else [const_index(0)] * 2, u.word_pad, n == u.words)
    first = [at[0], arith.MulIOp(at[1], const_index(u.pack)).result]
    vec = ir.VectorType.get([u.rows], elt)
    view = bank if rows == u.rows else _extent(bank, first, rows)
    got = transfer_read(vec, view, first if rows == u.rows else [const_index(0)] * 2, zero_of(elt), rows == u.rows)
    got = arith.TruncFOp(ir.VectorType.get([u.rows], ir.BF16Type.get()), got).result
    return vector.BitCastOp(u.word, got).result


def _single_words(u, at):
    """A whole register of an f32 A's rows at `at` as singles, not rounded: a row a word, so the words of its first
    `u.words` rows, then of the next, each its own vmatmul's."""
    from mlir.dialects import arith
    first = arith.MulIOp(at[1], const_index(u.pack)).result
    vec = ir.VectorType.get([u.words], ir.F32Type.get())
    return [bitcast(transfer_read(vec, u.a, [at[0], arith.AddIOp(first, const_index(row)).result],
                                  zero_of(ir.F32Type.get()), True), u.word)
            for row in range(0, u.rows, u.words)]


def _bound_rows(w):
    """The weights unit `w` of a dot with a k_bound, once a dot: a register's row numbers at B's own width
    (`k_rows`) and its zeros (`k_zero`), which _bounded compares and selects by."""
    import numpy as np
    from mlir.dialects import arith
    elems = ir.VectorType.get([w.rows], ir.IntegerType.get_signless(32 // w.pack))
    w.k_elems = elems
    w.k_rows = arith.ConstantOp(elems, ir.DenseElementsAttr.get(
        np.arange(w.rows, dtype=f"int{32 // w.pack}"), type=elems)).result
    w.k_zero = arith.ConstantOp(elems, ir.DenseElementsAttr.get_splat(
        elems, ir.IntegerAttr.get(elems.element_type, 0))).result


def _bounded(w, words, bound):
    """`words`, a register of weights, with its rows at and past `bound` (an index) zeros: one compare of its row
    numbers and one select of zero where it holds (a merge of an immediate zero, no zero register), at B's own width."""
    from mlir.dialects import arith, vector
    left = vector.BroadcastOp(w.k_elems, arith.IndexCastOp(w.k_elems.element_type, bound).result).result
    past = arith.CmpIOp(arith.CmpIPredicate.uge, w.k_rows, left).result
    kept = arith.SelectOp(past, w.k_zero, vector.BitCastOp(w.k_elems, words).result).result
    return vector.BitCastOp(w.word, kept).result


def _extent(bank, at, count):
    """The `[1, count]` view of the bank `bank` from `at` ([0, offset]): what reads past it reads as padding."""
    from mlir.ir import DenseI32ArrayAttr, DenseI64ArrayAttr, Operation, ShapedType, StridedLayoutAttr
    mt = ir.MemRefType(bank.type)
    layout = StridedLayoutAttr(mt.layout) if isinstance(mt.layout, StridedLayoutAttr) else None
    strides = list(layout.strides) if layout is not None else [mt.shape[-1], 1]
    dyn = ShapedType.get_dynamic_stride_or_offset()
    ty = ir.MemRefType.get([1, count], mt.element_type, StridedLayoutAttr.get(dyn, strides), mt.memory_space)
    return Operation.create("memref.subview", results=[ty], operands=[bank, at[1]], attributes={
        "static_offsets": DenseI64ArrayAttr.get([0, dyn]), "static_sizes": DenseI64ArrayAttr.get([1, count]),
        "static_strides": DenseI64ArrayAttr.get([1, 1]), "operandSegmentSizes": DenseI32ArrayAttr.get([1, 1, 0, 0])}
    ).results[0]


def _build_weights(u, n_tile, k_tile, n_upper, k_upper, k_rows, array=(0,)):
    """A panel staged as the v6e stages it: the first half of the depth, then the second (none with
    no upper K tile, XLA's K = 128), a push of rows at a time, deepest first; the vmatprep has the upper N tile's
    columns. Rows past the last tile's `k_rows`, or of no tile, are zeros. Transposed weights walk their columns."""
    from mlir.dialects import arith
    u, k_tile = _dot_of(u, k_tile)
    # Offsets are in the bank's elements, words where a word is `pack` of B's.
    k_at = arith.MulIOp(k_tile, const_index(u.k_step)).result
    upper, held = ((n_upper, (u.lanes if n_upper else 0) + u.lanes) if u.bt
                   else (k_upper, (u.lanes if k_upper else 0) + k_rows))
    for half, base in ((False, 0), (True, u.lanes)):
        if base and not upper:
            continue
        for row in range(base + u.lanes - u.wt.rows, base - 1, -u.wt.rows):
            _push_pair(u, n_tile, k_at, n_upper, half, row // u.wt.pack,
                       max(0, min(u.wt.rows, held - row)), array, (k_upper, k_rows))


def _push_pair(u, n_tile, k_at, n_upper, half, at, live, arrays=(0,), depth=None):
    """One register of a panel's rows at offset `at` into the depth's first or (`half`) second half: the
    vmatprep of the upper N tile (R 2, a pair that has one; none else, so its vmatmuls write the lower columns
    alone), then the vmatpush; `live` rows are B's, the rest zeros. Under a k_bound the rows at and past it are
    zeros: the vmatprep's masked (vmatprep.subr.msk), the vmatpush's register selected (_bounded). Transposed
    weights go by _push_pair_transposed."""
    from mlir.dialects import arith
    if u.bt:
        for array in arrays:
            _push_pair_transposed(u.wt, n_tile, k_at, half, at, live, array, depth)
        return
    w = u.wt
    bound = _rows_live(w, k_at, at, live) if w.k_bound is not None and live else None
    if w.regs > 1 and n_upper:
        upper = _words(w, w.b, _at(n_tile, True, w.b_ext, k_at, 1, at, w.b_base), live)
        if bound is not None:
            left = arith.IndexCastOp(ir.IntegerType.get_signless(64), bound).result
    lower = _words(w, w.b, _at(n_tile, False, w.b_ext, k_at, 1, at, w.b_base), live)
    lower = lower if bound is None else _bounded(w, lower, bound)
    for array in arrays:
        if w.regs > 1 and n_upper:
            _on(MxuPrepOp(upper, w.rvl, w.fmt, False) if bound is None
                else MxuPrepMskOp(upper, w.rvl, left, w.fmt), array)
        _on(MxuPushOp(lower, w.rvl, w.fmt, half), array)


def _rows_live(w, k_at, at, live):
    """Of the `live` rows of the weights' register at K word `k_at` + `at`, how many are below the dot's k_bound: an
    index from 0 to `live`."""
    from mlir.dialects import arith
    first = arith.AddIOp(k_at, const_index(at) if isinstance(at, int) else at).result
    first = arith.MulIOp(first, const_index(w.pack)).result
    left = arith.SubIOp(w.k_bound, first).result
    return arith.MaxSIOp(arith.MinSIOp(left, const_index(live)).result, const_index(0)).result


def _push_pair_transposed(u, n_tile, k_at, half, at, live, array, depth):
    """_push_pair of transposed weights, B a [K, N] buffer with K on the lanes: `live` columns of the N pair from
    `at` (words) at every depth, the K tile from the lanes and the next (`depth`'s upper) under the vmatprep;
    lanes past the last K tile's rows read zeros."""
    from mlir.dialects import arith
    k_upper, k_rows = depth
    if u.N < u.lanes:
        live = max(0, min(live, u.N - (at if isinstance(at, int) else 0) * u.pack))
    n_at = arith.MulIOp(const_index(n_tile) if isinstance(n_tile, int) else n_tile,
                        const_index(u.lanes // u.pack)).result
    base = arith.AddIOp(k_at, n_at).result
    base = base if u.b_base is None else arith.AddIOp(base, u.b_base).result
    base = arith.AddIOp(base, const_index(at) if isinstance(at, int) else at).result

    def lanes_of(words, last):
        if last and k_rows < u.lanes:
            return arith.SelectOp(u.live, words, u.zero).result
        return words
    if u.regs > 1:
        upper = (lanes_of(_words(u, u.b, [const_index(0), arith.AddIOp(base, const_index(u.k_step)).result], live),
                          True) if k_upper else u.zero)
        _on(MxuPrepOp(upper, u.rvl, u.fmt, False), array)
    lower = lanes_of(_words(u, u.b, [const_index(0), base], live), not k_upper)
    _on(MxuPushXposeOp(lower, u.rvl, u.fmt, half), array)


def _build_input(u, k_tile, m_idx, k_upper, k_rows, latch, m_rows, arrays=(0,)):
    """One register of `m_rows` rows of A: a vmatprep of the upper K tile (R 2 only), then the vmatmul, to each
    of `arrays`, read once; zero past `k_rows`; `latch` makes the staged weights active. Singles (u.singles) are a
    row a word: the register is `u.pack` vmatmuls, each with its vmatprep, the first the one that latches."""
    from mlir.dialects import arith
    u, k_tile = _dot_of(u, k_tile)
    size, span, base = u.a_ext, u.rows // u.pack, u.a_base
    if u.a_runs is not None:
        registers, gap = u.a_runs
        past = arith.MulIOp(arith.DivUIOp(m_idx, const_index(registers)).result, const_index(gap)).result
        base = past if base is None else arith.AddIOp(base, past).result

    def words_of(words, last):
        if last and k_rows < u.lanes:
            return arith.SelectOp(u.live, words, u.zero).result
        return words
    single = u.singles and m_rows == u.rows

    def read(k_up):
        at = _at(k_tile, k_up, size, m_idx, span, 0, base)
        return [words_of(w, k_up == bool(k_upper)) for w in
                (_single_words(u, at) if single else [_words(u, u.a, at, m_rows)])]
    uppers = None
    if u.regs > 1:
        uppers = read(True) if k_upper else [u.zero] * (u.pack if single else 1)
    fmt = SINGLES if single else u.fmt
    for i, lower in enumerate(read(False)):
        for array in arrays:
            if uppers is not None:
                _on(MxuPrepOp(uppers[i], u.rvl, fmt, True), array)
            _on(MxuMatmulOp(lower, u.rvl, fmt, bool(latch) and not i), array)


def _build_pops(u, n_tile, m_idx, n_upper, first, last, m_rows, n_at, dual=False, array=0):
    """One vmatmul's rows of `array`, `u.words` f32 (of an int8 dot, int32) at a time (the lower N tile, then
    the upper at R 2 when the pair has one: else its weights held no upper columns, so its vmatmul left none),
    added into C, the epilogue at the last; rows past `m_rows` are dropped. `dual`: arrays 0 and 1 hold the two K
    pairs' sums, which an int32 vpop adds as it takes them (vpop.add) and singles are popped from each and added
    (the v6e's vpop.f32 of each, vadd.f32)."""
    from mlir.dialects import arith, vector
    int32 = u.fmt == FORMAT_INT8
    sums = {}
    for row in range(0, u.rows, u.words):
        live = max(0, min(u.words, m_rows - row))
        for upper in (False, True)[:u.regs if n_upper else 1]:
            fmt = FORMAT_INT8 if int32 else POP_SINGLES
            got = bitcast(_on(MxuPopOp(u.word, u.rvl, upper, fmt), array, dual and int32).result, u.acc)
            if dual and not int32:
                more = bitcast(_on(MxuPopOp(u.word, u.rvl, upper, fmt), 1).result, u.acc)
                got = arith.AddFOp(got, more).result
            if not live:
                continue
            if live < u.words:
                got = vector.ExtractStridedSliceOp(ir.VectorType.get([live], u.acc.element_type), got,
                                                 [0], [live], [1]).result
            at = _at(n_tile, upper, u.c_ext, m_idx, u.rows, row, u.c_base)
            if first and u.zero_c:
                total = got
            else:
                total = (arith.AddIOp if int32 else arith.AddFOp)(
                    transfer_read(got.type, u.c, at, u.acc_pad, True), got).result
            # The sum's last write to C is left out when nobody reads C but the epilogue, which takes it here.
            if not (last and not u.c_read_after):
                transfer_write(total, u.c, at, True)
            if last and u.body is not None:
                sums.setdefault(upper, []).append(total)
                if row + u.words >= m_rows:
                    u.body.build(sums[upper], u.open[n_at + upper], m_rows,
                                 lambda k, each, step, base: _at(n_tile, upper, step // each, m_idx, u.rows // each, k, base),
                                 lambda: arith.MulIOp(m_idx, const_index(u.rows)).result)
