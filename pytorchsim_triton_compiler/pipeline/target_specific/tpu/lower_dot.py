"""lower_dot: every pytorchsim.dot onto the matrix unit (tpu/mxu.hpp), an array R lane tiles wide and deep
(R from the machine file) fed by vmatprep/vmatpush/vmatmul and drained by vpop."""
import sys
from collections import namedtuple
from itertools import groupby

from ... import toolchain
from ....contract.stop import Reason, Refusal
from ....contract.target import MXU_REGISTERS_KEY

toolchain.activate_bindings(sys.path)

import mlir.ir as ir  # noqa: E402

from ....dialect.pytorchsim import PaddedViewOp, StridedLoadOp  # noqa: E402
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
    allocate_in, bank_and_base, bank_layout, bank_strides, bank_view, build_a_scratchpad_alloc, fits_unshared,
    is_a_scratchpad_alloc, lane_round_view, view_of_slot)
from ....support.ir_utils import (  # noqa: E402
    FUSED_DOT_OP, array_kind, build_trip_loop, const_index, elem_bits, int_array, is_view, producer, transfer_read,
    transfer_write, view_source, zero_of)
from ....support.vcix import bitcast, i64 as a64, word_vector  # noqa: E402
from ....support.passes import pass_name  # noqa: E402

NAME = pass_name(__name__)

MARKERS = mm.MATMUL_OPS

FORBIDS = MARKERS + (PaddedViewOp.OPERATION_NAME,)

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
    3. Each run of dots that add into one C (_chains) rewritten as a stream of its own; the fills step 2 found dead
       go.
    `grid` is the launch grid, which bounds the program ids a masked load's bounds are made of. An
    input and a pop are one register each."""
    from ....support.ir_utils import walk
    vectorlane, vlen = subtarget.vector_lanes, subtarget.vlen_bits
    queue_entries, delay = _stated(subtarget)
    shape = _shape(subtarget)
    _peel_first_trips(module)
    chains = _chains([o for o in walk(module.operation) if o.name in mm.MATMUL_OPS], vectorlane, grid)
    arrays = int(subtarget.cp.get(UNITS_KEY, 1))
    facts = [_facts(c, chains[i - 1] if i else None, vectorlane, grid) for i, c in enumerate(chains)]
    dead = mxu.dead_initializers([f.init for f in facts if f.init is not None])
    dead += [nest for c, f in zip(chains, facts) if len(c) == 1
             for nest in _fills_past_live(c[0], f.live[1], vectorlane)]
    units = []
    zeroed = [o.operation for c, f in zip(chains, facts) for o in (c if f.init is not None else c[1:])]
    for c, f in zip(chains, facts):
        _refuse_fp8_unstated(subtarget, c[-1])
        units.append(_prepare(c, vectorlane, vlen, queue_entries, f, shape.registers, arrays, subtarget.cp, zeroed))
    held = None
    for c, u, f in zip(chains, units, facts):
        _keep_inputs(c, u, subtarget)
        held, ip, walks = held if f.follows else None, _walk_batch(u, ir.InsertionPoint(c[-1].operation)), _k_walks(u)
        for k_parts, before, after in zip(walks, [None] + walks, walks[1:] + [None]):
            held = _build_dot(u, ip, u.n_parts, k_parts, u.half or u.inputs,
                              _lag(vectorlane, u.rows, queue_entries, delay, shape, u.half or u.inputs, u.pack),
                              held, before, after)
        if u.batch > 1:
            held = None
        _finish(c, u)
    for nest in dead:
        nest.erase()
    return module


def _keep_inputs(chain, u, subtarget):
    """Has every input of a padded view that is made of several reads made once, for the first N pair of `u` that takes
    it, and read back from the scratchpad for the others, where a lane has the room."""
    if sum(part[1] for part in u.n_parts) * (1 + any(part[5] for part in u.k_parts)) < 2:
        return
    for link, o in zip(u.links, chain):
        again = {m for m in range(u.inputs) if isinstance(link.a, _PaddedView) and link.a.count_reads(u, m) > 1}
        if not again:
            continue
        func = o.operation
        while func.name != "func.func":
            func = func.parent
        shape = [u.lanes, u.k_each * u.inputs * u.words * (u.pack if u.singles else 1)]
        alloc = build_a_scratchpad_alloc(func, shape, ir.VectorType(u.word).element_type)
        if not fits_unshared(func, subtarget):
            producer(alloc).erase()
            continue
        allocate_in(alloc, o.operation.block)
        link.a.again, link.a.kept = again, bank_view(alloc, u.lanes)


def _k_walks(u):
    """The K parts of the dot `u` as what it walks all N pairs for in turn: a K pair, or the two of a dual N pair, at a
    time, as the v6e does, so that the first sums need the first rows of A's K alone; the whole of one N pair's."""
    if u.batch > 1 or len(u.links) > 1 or sum(part[1] for part in u.n_parts) == 1:
        return [u.k_parts]
    pairs = [(first + u.regs * (2 if dual else 1) * t, 1, upper, rows, dual, side)
             for first, count, upper, rows, dual, side in u.k_parts for t in range(count)]
    return [[p for p in pairs if p[0] == first] for first in dict.fromkeys(p[0] for p in pairs)]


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


def _facts(chain, before, lanes, grid):
    """_Facts of `chain`, `before` the one before it in program order, or None."""
    n_live, k_live = _live(chain[-1], lanes, grid)
    return _Facts(_zero_init(chain[0], lanes), (n_live, k_live * len(chain)),
                  before is not None and len(before) == len(chain) == 1 and _follows(before[0], chain[0]))


def _live(op, lanes, grid):
    """_live_tiles of the dot `op` as far as its operands' data reach."""
    from ....support.indexing_maps import MATMUL_K, MATMUL_N, matmul_axis
    A, B = op.operands[0], op.operands[1]
    known = mxu.program_ids(op, grid)
    reach = (mxu.data_reach(op, A, matmul_axis(op, 0, MATMUL_K), known),
             mxu.data_reach(op, B, matmul_axis(op, 1, MATMUL_K), known),
             mxu.data_reach(op, B, matmul_axis(op, 1, MATMUL_N), known))
    return _live_tiles(op, lanes, reach, known)


def _chains(dots, lanes, grid):
    """The dots as runs in order that each sum into one C (_adds_on): one stream over the K tiles of them all, whose
    pops add up what a dot of their operands side by side would, with one wait for the unit instead of one a dot."""
    out = []
    for o in dots:
        if out and _depths_fit([*out[-1], o], lanes) and _adds_on(out[-1], o, lanes, grid):
            out[-1].append(o)
        else:
            out.append([o])
    return out


def _depths_fit(dots, lanes):
    """Whether the K of `dots` are one size, but for the first's or the last's: that shorter one, each a tile alone."""
    depths = [mm.get_mnk(o)[2] for o in dots]
    short = [i for i, k in enumerate(depths) if k != max(depths)]
    return not short or max(depths) <= lanes and short in ([0], [len(dots) - 1])


def _adds_on(chain, op, lanes, grid):
    """Whether the dot `op` adds to the C the dots of `chain` leave, over K tiles all of which hold data, whole ones or
    a short one alone, with operands of their formats and sizes but K's that `op` writes none of, and nothing between
    the last of them and `op` touches data."""
    from ....dialect.pytorchsim import is_memory_effect_free
    from ....support.buffer_users import Operand, buffer_root
    from ....support.ir_utils import bounds_lives_only, writes_through_this_operand
    before = chain[-1]
    a, b = before.operation, op.operation
    if a.block != b.block or a.operands[2] != b.operands[2] or a.name == FUSED_DOT_OP \
            or any(mm.get_k_bound(o) is not None or array_kind(o) == "batch_matmul" for o in (before, op)):
        return False
    if mm.get_mnk(before)[:2] != mm.get_mnk(op)[:2] or _transposed_weights(before) != _transposed_weights(op) \
            or [_operand(before, i) for i in (0, 1)] != [_operand(op, i) for i in (0, 1)]:
        return False
    K = mm.get_mnk(before)[2]
    read = {buffer_root(v) for o in (*chain, op) for v in list(o.operands)[:2]}
    if K > lanes and K % lanes or any(
            buffer_root(v) in read for k, v in enumerate(b.operands)
            if isinstance(v.type, ir.MemRefType) and writes_through_this_operand(b, Operand(k))):
        return False
    if ir.MemRefType(b.operands[1].type).shape[0] > lanes and \
            bank_strides(a.operands[1])[0] != bank_strides(b.operands[1])[0]:
        return False        # the weights' lane rounds are walked by one pitch
    ops = [o.operation for o in a.block.operations]
    if not all(is_memory_effect_free(o) or bounds_lives_only(o) for o in ops[ops.index(a) + 1:ops.index(b)]):
        return False
    return all(_live(o, lanes, grid) == tuple(-(-n // lanes) for n in mm.get_mnk(o)[1:]) for o in (before, op))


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
    loops = [o for o in walk(module.operation, "scf.for")
             if any(_carries(x.operation) for x in o.regions[0].blocks[0].operations)]
    for loop in reversed(loops):
        trips = trip_count(loop)
        if trips is None or trips < 2 or len(loop.results) or len(loop.operands) > 3:
            continue
        lb, _, step = loop_bounds(loop)
        for buffer in [r for o in walk(loop) for r in o.results if is_a_scratchpad_alloc(r)]:
            allocate_in(buffer, loop.block)
        _clone_trip(loop, lb, ir.InsertionPoint(loop))
        for dot in [x.operation for x in loop.regions[0].blocks[0].operations if _carries(x.operation)]:
            dot.attributes[mm.CARRIED] = ir.UnitAttr.get()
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
    from ....support.buffer_users import buffer_users
    from ....support.ir_utils import get_op_in_block, producer
    root = mxu.buffer_root(buf)
    scope = producer(root).block if isinstance(root, ir.Value) and is_a_scratchpad_alloc(root) else None
    readers = [u.op for u in buffer_users(buf) if u.reads and not (u.operand_number == 2 and u.op in zeroed)]
    o = op.operation
    while o is not None and o.name != "func.func":
        hosts = [get_op_in_block(r, o.block) for r in readers]
        if any(h is not None and o.is_before_in_block(h) for h in hosts):
            return True
        if o.block == scope:
            return False
        o = mxu._parent(o)
        o = o.operation if o is not None and hasattr(o, "operation") else o
        loops = ("scf.for", "scf.while", "affine.for")
        if o is not None and o.name in loops and any(mxu.within(r, o) for r in readers):
            return True
    return False


def _zero_init(op, lanes):
    """mxu's proof that C holds zero over every element the pops touch -- here all of C: its last writer
    in the block is a zero-splat store nest over them. None otherwise. pytorchsim-bufferize fills a zero C
    again before each dot that takes it, so none is copied in."""
    C = op.operands[2]
    if array_kind(op) == "batch_matmul" or (any(mxu.buffer_root(v) == mxu.buffer_root(C) for v in op.operands[:2])
            or not mxu.is_plain(C)):
        return None
    M, N, _ = mm.get_mnk(op)
    runs = [(0, -(-N // lanes) * M)]
    writer = mxu.last_writer(op.operation, C)
    filled = None if writer is None else mxu.store_nest(writer, C)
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


def _prepare(chain, lanes, vlen, queue, facts, regs, arrays, cp, zeroed):
    """The _Unit `chain`'s stream is built from (_build_dot), an input and a pop `vlen` bits wide in a lane.
    Short dimensions take the whole last tile, as the v6e pads; lane tiles past the operands' data
    (facts.live) are not computed. `cp`: what the machine states of its units."""
    from mlir.dialects import arith

    op = chain[-1]
    B, C = op.operands[1], op.operands[2]
    acc_elt = ir.MemRefType(C.type).element_type
    (fmt, pack, elt), (fmt_b, pack_b, b_elt) = _operand(op, 0), _operand(op, 1)
    M, N, _ = mm.get_mnk(op)
    depths = [mm.get_mnk(o)[2] for o in chain]
    K = max(depths)
    _refuse_formats(op, acc_elt)
    words = vlen // 32
    rows = words * pack
    bt = _transposed_weights(op)
    for depth in sorted(set(depths)):
        _refuse(op, M, depth, rows, pack, queue, elt, acc_elt)
        if (N if bt else depth) % pack_b:
            raise mm.ArrayRefusal(f"matmul {'N' if bt else 'K'}={N if bt else depth} rows of {b_elt} end inside a word "
                                  f"of {pack_b}, so its tiles start inside one: {op}")
    if bt and (N % lanes and N > lanes or mm.get_k_bound(op) is not None or array_kind(op) == "batch_matmul"):
        raise mm.ArrayRefusal(f"transposed weights the transposed push cannot take: N={N} past one tile and no "
                              f"multiple of {lanes} lanes, a k_bound on K riding the lanes, or a batch: {op}")
    if mm.get_k_bound(op) is not None and array_kind(op) == "batch_matmul":
        raise mm.ArrayRefusal(f"a batched dot with a k_bound: {op}")

    i32 = ir.IntegerType.get_signless(32)
    word_ty = ir.VectorType.get([words], i32)
    inputs = -(-M // rows)
    k_tiles = -(-K // lanes)
    n_live, k_live = facts.live
    # The last K tile computed is short only when it is its dot's own last tile.
    k_rows = _tail(depths[-1], lanes) if k_live == k_tiles * len(chain) else lanes
    u = _Unit(lanes=lanes, regs=regs, words=words, rows=rows, pack=pack, fmt=fmt, M=M, K=K, N=N, bt=bt,
              k_step=(bank_strides(B)[0] if bt else lanes) // pack_b, word=word_ty,
              acc=ir.VectorType.get([words], acc_elt), inputs=inputs,
              last_rows=_tail(M, rows), k_rows=k_rows, k_lower=min(K, lanes), k_each=k_tiles,
              batch=_batch_of(op, M, K, pack), a_base=None, b_base=None, c_base=None, k_bound=None, a_rows=0)
    u.singles = bool(int(cp.get(SINGLES_KEY, 0))) and isinstance(elt, ir.F32Type)
    u.b_ext, u.c_ext = bank_strides(B)[0] // pack_b, u.batch * M
    # Matrices of one N tile lie as the N tiles of one dot do, but that each has an A of its own: one stream.
    if u.batch > 1 and N <= lanes:
        u.b_ext, u.c_ext, u.a_rows = K // pack_b, M, M // pack
    ip = ir.InsertionPoint(op)
    with ip:
        u.rvl = arith.ConstantOp(ir.IntegerType.get_signless(64), a64(words)).result
        u.zero = arith.ConstantOp(word_ty, ir.DenseElementsAttr.get_splat(
            word_ty, ir.IntegerAttr.get(i32, 0))).result
        u.links = [_link_of(o, lanes, (rows, pack, elt), (pack_b, b_elt)) for o in chain]
        u.padded = any(isinstance(link.a, _PaddedView) for link in u.links)
        u.c = bank_view(C, lanes)
        u.word_pad = zero_of(i32)
        u.acc_pad = zero_of(acc_elt)
        # The lanes below each number a short K tile ends at or a source of a _PaddedView begins at.
        u.below = {n: _lanes_below(word_ty, n) for n in sorted(
            {min(depths[0], lanes), u.k_rows, u.k_lower, *(
                share.lane for link in u.links if isinstance(link.a, _PaddedView) for share in link.a.shares)}
            - {0, lanes})}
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
    leads = depths[0] < K       # the first dot is shorter than the others: a panel of its own
    k_pairs = _pairs(k_live - leads, u.k_rows, u.k_lower, regs)
    if leads:
        k_pairs = [(0, 1, False, depths[0])] + [(first + 1, *rest) for first, *rest in k_pairs]
    n_pairs = [(0, u.batch, False, lanes)] if u.a_rows else _pairs(n_live, lanes, lanes, regs)
    n_parts, k_parts = _spread(n_pairs, k_pairs, regs, arrays)
    pairs_total = sum(part[1] for part in k_parts)
    u.zero_c = facts.init is not None
    u.carried = mm.CARRIED in chain[0].attributes
    u.body = None
    if op.name == FUSED_DOT_OP:
        with ip:
            u.body = FusedBody(op, lanes, rows, word_ty)
    # The product's last write to C is left out when nothing after the dot reads C: its body takes it at the pops.
    u.c_read_after = u.body is None or _read_after(op, C, zeroed)
    u.n_parts, u.k_parts = n_parts, k_parts
    # A dot of one panel leaves an array idle: both take the panel, array 1 the second half of the inputs. One of a K tile
    # and an N tile leaves three quarters of an array idle: each half of its depth holds the panel (u.twin), for a half of
    # the columns, and takes rows of its own, where those outlast the weights staged for them.
    u.half, u.twin, u.arrays = 0, False, tuple(range(arrays))
    if (inputs > 1 and pairs_total == 1
            and (u.a_rows or sum(part[1] for part in n_parts) == 1) and not n_parts[0][4] and not k_parts[0][4]):
        u.twin = (regs > 1 and not bt and not n_parts[0][2] and not k_parts[0][2]
                  and -(-inputs // (2 * arrays)) >= _staged_under(u, cp))
        runs = arrays * (1 + u.twin)
        u.half = -(-inputs // runs) if runs > 1 else 0
    elif arrays > 1:
        plain = [p + (False, None) for p in k_pairs]
        panels = sum(p[1] for p in plain)
        if (len(n_parts) == 1 and n_parts[0][1] == 1 and not n_parts[0][4] and not u.a_rows and panels % 2
                and -(-inputs // 2) >= _staged_under(u, cp) and panels * -(-inputs // 2) < pairs_total * inputs):
            u.k_parts, u.half = plain, -(-inputs // 2)
    # The body's rows the pops are in (fused_body.Row), by in-lane row: opened before a pair's first
    # last pops, closed after its last.
    u.open = {}
    return u


def _staged_under(u, cp):
    """The inputs that enter an array in the cycles a panel's weights take to be staged on it: what each of their
    registers holds back the next (0 where the machine `cp` does not state it), the rows of A an array takes a cycle."""
    from .generic_sched.units.mxu import FORMAT, PUSH_CYCLES, XPOSE_PUSH_CYCLES
    held = (cp.get(XPOSE_PUSH_CYCLES if u.bt else PUSH_CYCLES) or {}).get(MACS_MEMBER.get(u.wt.fmt & FORMAT, "f32"), 0)
    return -(-u.regs * u.wt.pushes * held * _rows_a_cycle(cp, u.regs, u.fmt) // u.rows)


def _rows_a_cycle(cp, regs, fmt):
    """The rows of A in format `fmt` an array of `regs` registers takes a cycle."""
    from .generic_sched.units.mxu import FORMAT
    return regs * (cp.get(MACS_KEY) or {}).get(MACS_MEMBER.get(fmt & FORMAT, "bf16"), 1)


def _runs_of(A, rows, pack):
    """(registers of `rows` rows in a run, words between two runs) of an A whose rows are runs a pitch apart, one axis
    for the runs and one for a run's rows; None for one whose rows are one run."""
    shape = list(ir.MemRefType(A.type).shape)
    if len(shape) != 3 or bank_strides(A)[1] == shape[2]:
        return None
    return shape[2] // rows, (bank_strides(A)[1] - shape[2]) // pack


def _unreshaped(v):
    """The op that defines the dot operand `v`, or what it is a reshape of; None where a block argument does."""
    o = producer(v)
    while o is not None and o.name in ("memref.collapse_shape", "memref.expand_shape"):
        o = producer(o.operands[0])
    return o


def _padded_view_of(v):
    """The pytorchsim.padded_view the dot operand `v` is, through its reshapes, or None."""
    o = _unreshaped(v)
    return o if o is not None and o.name == PaddedViewOp.OPERATION_NAME else None


# A _PaddedView's lanes from `lane` on: the bank of the source they read, the rows there from one lane round to the
# next, the rows the source has, and the one each row of the view is, -1 for a zero, a run of them `step` apart.
_Share = namedtuple("_Share", "lane bank pitch rows places step")


class _PaddedView:
    """A dot's A that is a pytorchsim.padded_view, which no buffer holds: a register of an input is made of reads that
    each have the rows of a run of a source in their places, with zeros in the others. Which those are is known input by
    input, so each is built apart; the inputs `again` are made once and kept for the other N pairs (_keep_inputs)."""

    @staticmethod
    def of(v, lanes):
        """The _PaddedView of the dot operand `v`; None where a buffer holds it."""
        op = _padded_view_of(v)
        return None if op is None else _PaddedView(op, lanes)

    def __init__(self, op, lanes):
        import numpy as np
        depth, *sizes = ir.MemRefType(op.results[0].type).shape
        count, at = len(op.operands), np.indices(sizes)
        bounds = np.reshape(int_array(op.attributes["bounds"]), (count, -1, 2))
        strides = int_array(op.attributes["strides"])
        rows, step = np.tensordot(strides, at, 1), next((s for n, s in zip(sizes[::-1], strides[::-1]) if n > 1), 1)
        self.shares, self.again, self.kept = [], set(), None
        for k, (source, start) in enumerate(zip(op.operands, int_array(op.attributes["starts"]))):
            within = np.all([(low <= i) & (i < high) for i, (low, high) in zip(at, bounds[k])], axis=0)
            self.shares.append(_Share(k * depth // count, lane_round_view(source, lanes), bank_strides(source)[0],
                                      ir.MemRefType(source.type).shape[1],
                                      np.where(within, start + rows, -1).reshape(-1), step))

    def count_reads(self, u, m):
        """The reads input `m` is made of."""
        import numpy as np
        held = [(share, share.places[m * u.rows:(m + 1) * u.rows]) for share in self.shares]
        return sum(len(np.unique((p - share.step * np.arange(len(p)))[p >= 0])) for share, p in held)

    def words(self, u, tile, m, single):
        """Input `m` of K tile `tile` as the unit takes it: its words, with `single` those of each of its vmatmuls."""
        from mlir.dialects import arith
        if m not in self.again:
            return self._make(u, tile, m, single)
        each = u.pack if u.singles else 1       # the words of one input, a register each
        first = arith.MulIOp(const_index(tile) if isinstance(tile, int) else tile,
                             const_index(u.inputs * each * u.words)).result
        places = [[const_index(0), arith.AddIOp(first, const_index((m * each + k) * u.words)).result]
                  for k in range(u.pack if single else 1)]
        if not u.fresh:
            return [transfer_read(u.word, self.kept, at, u.word_pad, True) for at in places]
        words = self._make(u, tile, m, single)
        for word, at in zip(words, places):
            transfer_write(word, self.kept, at, True)
        return words

    def _make(self, u, tile, m, single):
        """words, made of reads of the sources."""
        from mlir.dialects import arith
        # f32 rows as many as one instruction reaches at a time.
        count = u.words if isinstance(ir.MemRefType(self.shares[0].bank.type).element_type, ir.F32Type) else u.rows
        words = None
        for share in self.shares:
            got = [_read_places(share, tile, m * u.rows + row, count) for row in range(0, u.rows, count)]
            got = [bitcast(x, u.word) for x in got] if single else [_packed(u, got)]
            words = got if words is None else [
                arith.SelectOp(u.below[share.lane], x, y).result for x, y in zip(words, got)]
        return words


def _read_places(share, tile, row, count):
    """Rows [`row`, `row` + `count`) of K tile `tile` of a _PaddedView, in every lane what `share` has there: a read for
    each run of its source's rows among them, and zeros elsewhere. A run of rows apart is read from its own first and
    moved to its places: LLVM would fold a merge of it into a masked load, which goes element by element."""
    import numpy as np
    from mlir.dialects import vector
    ty = ir.VectorType.get([count], ir.MemRefType(share.bank.type).element_type)
    places, held = np.full(count, -1), share.places[row:row + count]
    places[:len(held)] = held
    steps = share.step * np.arange(count)
    firsts = places - steps         # the source's row a register starts at that has a row in its place
    got, unread = None, np.zeros(count, bool)
    for first in np.unique(firsts[places >= 0]):
        run = (firsts == first) & (places >= 0)
        if got is None:
            at = first + steps
            got, unread = _read_run(share, tile, int(first), ty), \
                (places < 0) & (0 <= at) & ((at < share.rows) | (share.step > 1))
        elif share.step == 1:
            got = _merged(run, _read_run(share, tile, int(first), ty), got)
        else:
            to = int(np.argmax(run))
            got = _shuffled(got, _read_run(share, tile, int(places[to]), ty),
                            np.where(run, count + np.arange(count) - to, np.arange(count)))
    if got is not None and not unread.any():
        return got
    zeros = vector.BroadcastOp(ty, zero_of(ty.element_type)).result
    return zeros if got is None else _merged(unread, zeros, got)


def _read_run(share, tile, first, ty):
    """A register `ty` of K tile `tile` of `share`'s source, its rows `share.step` apart from row `first` on. Where the
    source has no row: zeros before those it has, and behind them too where the rows follow each other."""
    from mlir.dialects import arith, vector
    count, pad, step = ty.shape[0], zero_of(ty.element_type), share.step
    lead = max(0, -(first // step))     # the rows before the source's first
    held = min(count, -((first - share.rows) // step)) - lead
    base = tile * share.pitch if isinstance(tile, int) else arith.MulIOp(tile, const_index(share.pitch)).result
    at = _plus(base, first + step * lead)
    at = [const_index(0), const_index(at) if isinstance(at, int) else at]
    if held == count and step == 1:
        return transfer_read(ty, share.bank, at, pad, True)
    got = (transfer_read(ty, _extent(share.bank, at, held), [const_index(0)] * 2, pad) if step == 1 else
           StridedLoadOp(ty, share.bank, at, step, held).result)
    if not lead:
        return got
    rows = [i if i < lead else count + i - lead for i in range(count)]
    return _shuffled(vector.BroadcastOp(ty, pad).result, got, rows)


def _shuffled(x, y, rows):
    """The register of the `rows` of `x` and, behind them, `y`."""
    return ir.Operation.create("vector.shuffle", results=[x.type], operands=[x, y], attributes={
        "mask": ir.DenseI64ArrayAttr.get([int(row) for row in rows])}).results[0]


def _merged(rows, x, y):
    """The register `x` in its `rows` (whether, row by row), `y` in the others. As integers: LLVM merges zeros into them
    in one instruction, into a bf16 vector from a register of zeros."""
    from mlir.dialects import arith
    ty = ir.VectorType(x.type)
    mask, bits = ir.VectorType.get(ty.shape, ir.IntegerType.get_signless(1)), word_vector(ty)
    where = arith.ConstantOp(mask, ir.DenseElementsAttr.get(rows, type=mask)).result
    return bitcast(arith.SelectOp(where, bitcast(x, bits), bitcast(y, bits)).result, ty)


# A dot of a chain: the bank of its A or its _PaddedView, the word there its A starts at (None: the first), the words
# from one lane round to the next, _runs_of it; the bank of its B and the word it starts at. K tile k of the chain is
# tile k % _Unit.k_each of the dot of link k // _Unit.k_each.
_Link = namedtuple("_Link", "a a_base a_ext a_runs b b_base")


def _link_of(op, lanes, a_form, b_form):
    """The _Link of the dot `op`, its A in `a_form` (rows a register, rows a word, element) and its B in `b_form` (rows a
    word, element)."""
    (rows, pack, elt), (pack_b, b_elt) = a_form, b_form

    def bank_of(v, each, e):
        bank, base = bank_and_base(v, lanes, each)
        return bank if isinstance(e, ir.F32Type) else lib_pack.pack(bank, op), base
    A, B = list(op.operands)[:2]
    padded = _PaddedView.of(A, lanes)
    (a, a_base), runs = (bank_of(A, pack, elt), _runs_of(A, rows, pack)) if padded is None else ((padded, None), None)
    return _Link(a, a_base, bank_strides(A)[0] // pack, runs, *bank_of(B, pack_b, b_elt))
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
    # A half of a panel: the depth, or of transposed weights the columns, of which B has no more than N. A push moves
    # the ones before it along, so the last lands on column 0 however many there are.
    w.extent = min(u.N, lanes) if u.bt else lanes
    w.pushes = -(-w.extent // rows)
    if (pack_b, rows) != (u.pack, u.rows):
        w.rvl = arith.ConstantOp(ir.IntegerType.get_signless(64), a64(words)).result
        w.zero = arith.ConstantOp(word, ir.DenseElementsAttr.get_splat(word, ir.IntegerAttr.get(i32, 0))).result
    w.below = {n: _lanes_below(word, n) for n in u.below} if u.bt else {}
    return w


def _transposed_weights(op):
    """Whether the dot's B is laid with K on the lanes ([K, N], the anchor's choice for a B that is a transposed
    tile): the unit takes it pushed transposed (vmatpush.xpose)."""
    from ....support.indexing_maps import MATMUL_K, matmul_axis
    return matmul_axis(op, 1, MATMUL_K) == 0


def _finish(chain, u):
    """`chain`'s dots gone once their stream is built, its body run at its pops."""
    if u.open:
        raise RuntimeError(f"{NAME}: the body's rows {sorted(u.open)} were never closed")
    for op in chain:
        inputs = op.operands[0]
        op.erase()
        _erase_views(inputs)


def _erase_views(v):
    """The views that make `v`, erased where nothing reads them any more."""
    o = producer(v)
    while o is not None and is_view(o) and not list(o.results[0].uses):
        v = view_source(o)
        o.erase()
        o = producer(v)


def _stepped(base, k, n):
    """The word `k` (an index value) times `n` past `base`, None for 0."""
    from mlir.dialects import arith
    return _past(base, arith.MulIOp(k, const_index(n)).result)


def _past(base, at):
    """The sum of two words, either None for 0."""
    from mlir.dialects import arith
    return at if base is None else base if at is None else arith.AddIOp(base, at).result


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


def _build_dot(u, ip, n_parts, k_parts, inputs, lag, held=None, before=None, after=None):
    """The stream of the dot `u`: per (N pair, K pair) a panel, then its inputs, popped `lag` positions behind;
    then the drain, each N pair code of its own. `held` is the panel the dot before left staged (_follows), not
    staged again; the panel left staged is returned. `before`, `after`: the K parts the dot walks before `k_parts` and
    after them (_k_walks), or None; the last pair stages the first panel of those after."""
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
            return tuple(live for *_, live in _runs(u, v))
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
        return (n_tile_of(i) + past, upper, dual) + k_pairs[q] + (u.fmt, u.K, bool(u.half), u.twin, u.bt)
    reuse = before is None and held is not None and held == staged(0, 0)

    def is_first(q):
        """Whether K pair `q` is the first whose rows its columns of C take."""
        return before is None and (q == 0 or sides[q] is not None and q == sides.index(sides[q]))

    def is_last(q):
        """Whether K pair `q` is the last of the dot."""
        return after is None and q == last_k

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
        if after is not None:
            first, _, *rest, side = after[0]
            past, upper, dual = n_of(0, side)
            return (n_tile_of(0) + past, upper, dual, first, *rest)
        return None

    def runs_body(segments):
        """Whether the pops of a pair's `segments` (plan) run the body."""
        return u.body is not None and any(pop is not None and pop.last for _, _, pop in segments)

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
        done = 0
        for k_first, part_pairs, k_upper, k_rows, dual, side in k_parts:
            past, _, n_dual = n_of(n_index, side)
            u.fresh = not n_index and not side
            with n_ip:
                n_tile = _plus(n_first, past)
            kstep = u.regs * (2 if dual else 1)
            q = done
            end = done + part_pairs
            while q < end:
                pl, hi = plan(i, q), q + 1
                kept = reuse and n_index == 0 and q == 0    # its panel is in the unit already
                staged_before = q > 0 or n_index > 0 or before is not None      # the pair before stages this one's
                # A loop's trips share one body: a pair whose panel the one before staged is not
                # looped with one that stages its own, nor one whose pops open the body's rows with another.
                while (len(u.links) == 1 and staged_before and not runs_body(pl) and q + 1 < end and hi + 1 < end
                       and plan(i, hi) == pl):
                    hi += 1
                at = k_first + kstep * (q - done)
                k_ip, k_tile = _trip_loop(n_ip, at, hi - q, kstep) if len(u.links) == 1 else (n_ip, at)
                if q + 1 < end:
                    with k_ip:
                        ahead = (n_tile, n_upper, n_dual, _plus(k_tile, kstep), k_upper, k_rows, dual)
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
            done += part_pairs
    def code_of(i):
        """What build_n builds for N pair `i`, its tiles aside: the pairs' plans, whether a
        pair follows and whether that one has an upper tile (its panel is staged ahead), and the upper
        tiles of the pairs its pops are of; each with whether it is dual."""
        backs = sorted({pop.back for q in range(pt) for _, _, pop in plan(i, q) if pop is not None})
        return (n_upper_of(i), n_dual_of(i), i + 1 < n_count,
                i + 1 < n_count and (n_upper_of(i + 1), n_dual_of(i + 1)),
                tuple((n_upper_of(i - b), n_dual_of(i - b)) for b in backs),
                i > 0, tuple(plan(i, q) for q in range(pt)))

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
    for b_lo, b_hi, (g_b, _) in _plan_drain(total, lag, inputs, short):
        n_b, k_b = divmod(g_b, pt)
        past, _, n_dual = n_of(n_b, sides[k_b])
        n_at, offsets = n_tile_of(n_b) + past, _n_offsets(u, n_dual)
        first = is_first(k_b)
        if is_last(k_b):
            for _, off in offsets:
                _open_rows(u, ip, n_at + off, n_upper_of(n_b))
        d_ip, row, close = _pop_loop(ip, b_lo % inputs, b_hi - b_lo, u)
        with d_ip:
            _in_turn(_build_pops(u, const_index(n_at + off), _plus(row, m_off), n_upper_of(n_b), first, is_last(k_b),
                                 live, n_at + off, k_pairs[k_b][3], array, half)
                     for array, half, off, m_off, live in _popped(u, n_dual, b_lo % inputs))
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
            u.a_base = _stepped(None, n_tile, u.a_rows)

    def row_of(m, m_lo, p_row):
        """The row popped before input `m` (an int, or an index value) of a segment from `m_lo`."""
        if isinstance(m, int):
            return const_index(p_row + m - m_lo)
        if p_row == m_lo:
            return m
        if p_row > m_lo:
            return arith.AddIOp(m, const_index(p_row - m_lo)).result
        return arith.SubIOp(m, const_index(m_lo - p_row)).result

    if weights or staged_rest:
        with ip:
            _Staging(u, (n_tile, n_upper, n_dual, k_tile, k_upper, k_rows, dual),
                     0 if weights else inputs).build_rest()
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
            # stage the same (_Staging.key), then the inputs past the staging; one of padded views each.
            staging = st is not None and v < st.end
            hi = v + 1
            if v > 0:
                stop = min(v_hi, st.end) if staging else v_hi
                while hi < stop and not u.padded and (not staging or st.key(hi) == st.key(v)):
                    hi += 1
            at, mv, close = _pop_loop(ip, v, hi - v, u if pop is not None else None)
            if hi - v == 1:
                mv = v
            if pop is not None:
                with at:
                    tile, upper, p_dual = target(pop)
                    row = row_of(mv, v_lo, pop.row)
                    _in_turn(_build_pops(u, _plus(tile, off), _plus(row, m_off), upper, pop.first, pop.last,
                                         live, tile_at(pop)[0] + off, pop.dual, array, half)
                             for array, half, off, m_off, live in _popped(u, p_dual, pop.row + v - v_lo))
            with at:
                for k, _, upper, rows in feeds if u.half else ():
                    for array, runs in groupby(_runs(u, v), key=lambda run: run[0]):
                        (_, _, m_off, live), *beside = runs
                        _build_input(u, k, _plus(mv, m_off), upper, rows, v == 0 and (weights or staged_rest),
                                     live, (array,), [(_plus(mv, off), held) for _, _, off, held in beside])
                for k, arrays, upper, rows in feeds if not u.half else ():
                    _build_input(u, k, mv, upper, rows, v == 0 and (weights or staged_rest), u.rows_of(v), arrays)
                if staging:
                    st.build(v, None if hi - v == 1 else (mv, v))
            close()
            v = hi
        if ends:
            finished(ip, pop.back)


class _Staging:
    """How the panel `ahead` is staged under a pair's `inputs` inputs, as the v6e stages it: its P prep/push pairs
    (_weights_unit's `pushes` a half of the depth, the first half then the second -- none with no upper K tile, XLA's
    K = 128 -- deepest first; the vmatprep has the upper N tile's columns; rows past the last tile's, or of no tile, are
    zeros; transposed weights walk their columns), one after each input from the first (which latched) on, on each array
    in turn. With fewer inputs than pairs the rest is pushed before the next pair's first input (build_rest): more after
    an input keeps their registers live across its pops and spills."""

    def __init__(self, u, ahead, inputs):
        self.u = u
        self.n_tile, self.n_upper, self.n_dual, self.k_tile, self.k_upper, self.k_rows, self.dual = ahead
        self.half = u.wt.pushes
        self.depths = [self._sched((upper, rows)) for _, _, _, upper, rows in
                       _panels(u, 0, 0, self.n_dual, self.dual, self.k_upper, self.k_rows)]
        self.P = max((2 if upper else 1) * self.half for upper, _ in self.depths)
        self.end = min(inputs, self.P)

    def _sched(self, depth):
        """What a panel's pairs walk: its depth (upper, rows), or with transposed weights its columns."""
        return (self.n_upper, self.u.wt.extent) if self.u.bt else depth

    def _pair(self, j, depth):
        """(whether it stages the depth's second half, the row, of its rows how many are B's) of pair j of an
        array whose panel is `depth` (upper, rows) deep, or None past its pairs; transposed, of its columns."""
        u = self.u.wt
        upper, rows = self._sched(depth)
        if j >= (2 if upper else 1) * self.half:
            return None
        h, k = divmod(j, self.half)
        row = h * u.lanes + (self.half - 1 - k) * u.rows
        held = rows if h or not upper or u.bt else u.k_lower
        return bool(h), row, max(0, min(u.rows, h * u.lanes + held - row))

    def key(self, m):
        """What input m stages but where: on each array its pair's half and how many of its rows are B's."""
        return tuple(None if p is None else (p[0], p[2]) for p in (self._pair(m, d) for d in self.depths))

    def _k_at(self):
        """(array, N tile, _KPlace of its K pair, depth) of each array the panel goes to."""
        n_tile = const_index(self.n_tile) if isinstance(self.n_tile, int) else self.n_tile
        return [(array, n, _k_place(self.u, k), (upper, rows)) for array, n, k, upper, rows in
                _panels(self.u, n_tile, self.k_tile, self.n_dual, self.dual, self.k_upper, self.k_rows)]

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
        for array, n_tile, k_at, (half, _, live), depth in k_ats:
            _push_pair(u, n_tile, k_at, self.n_upper, half, off, live, u.arrays if u.half else (array,), depth)

    def build_rest(self):
        """The pairs no input staged."""
        u, k_ats = self.u, self._k_at()
        for j in range(self.end, self.P):
            for array, n_tile, k_at, depth in k_ats:
                p = self._pair(j, depth)
                if p is not None:
                    _push_pair(u, n_tile, k_at, self.n_upper, p[0], p[1] // u.wt.pack, p[2],
                               u.arrays if u.half else (array,), depth)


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


def _pairs(tiles, last, each, regs):
    """(first tile, trips, whether each trip has an upper tile, rows of each trip's last tile) for groups of
    `regs` tiles of `each` rows, then an odd last tile; a last group shorter than the others goes apart."""
    whole, odd = tiles // regs, tiles % regs
    apart = not odd and last < each
    out = []
    if whole - apart:
        out.append((0, whole - apart, regs > 1, each))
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
    """(N parts, K parts) as _split's, each K part with the N pair of a dual one it is for (None: all of it): with two
    arrays the K pairs by twos, or the N pairs where array 0 is then left fewer (N pair, K pair) panels, but those K
    pairs that go by twos for one N pair and then the other, as the v6e adds both arrays' rows to a sum it reads once
    and splits an odd last K pair alone over N; with one array, none dual."""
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
    the next K tiles (`k_dual`, of the (upper, rows) it holds, else the pair's) or the next N pair (`n_dual`). The upper K
    tile of a twin panel is the lower one again."""
    if k_dual:
        upper, rows = k_dual if isinstance(k_dual, tuple) else (k_upper, k_rows)
        return [(0, n_tile, k_tile, k_upper, k_rows), (1, n_tile, _plus(k_tile, u.regs), upper, rows)]
    if n_dual:
        return [(0, n_tile, k_tile, k_upper, k_rows), (1, _plus(n_tile, u.regs), k_tile, k_upper, k_rows)]
    return [(0, n_tile, k_tile, k_upper or u.twin, k_rows)]


def _runs(u, m):
    """(array, half of its depth, the input its run starts at, rows) of each run of the inputs at position `m` of a dot
    cut over its rows (u.half); a run that is over beside one of its array that is not has no rows."""
    starts = [(a, h, (a * (1 + u.twin) + h) * u.half) for a in u.arrays for h in range(1 + u.twin)]
    return [(a, h, at, u.rows_of(m + at) if m + at < u.inputs else 0) for a, h, at in starts
            if m + at - h * u.half < u.inputs]


def _n_offsets(u, n_dual):
    """(array, N tile offset) of each array an N pair's pops come from."""
    return [(0, 0), (1, u.regs)] if n_dual else [(0, 0)]


def _popped(u, n_dual, m):
    """(array, half of its columns, N tile offset, input offset, rows) of what input position `m` of an N pair is popped
    from; the first half where the columns are the N pair's."""
    if u.half:
        return [(array, half, 0, m_off, live) for array, half, m_off, live in _runs(u, m)]
    return [(array, 0, off, 0, u.rows_of(m)) for array, off in _n_offsets(u, n_dual)]


def _in_turn(parts):
    """What the generators `parts` build, a step of each in turn: a unit starts its instructions in their order, so what
    two arrays do at once stands side by side."""
    parts = list(parts)
    while parts:
        parts = [part for part in parts if next(part, parts) is None]


def _on(op, array, add=False):
    """`op` (a unit op) for `array`, a vpop that also adds the next array's rows with `add`; array 0 unmarked."""
    o = op.operation if hasattr(op, "operation") else op
    if array:
        o.attributes[ARRAY_ATTR] = ir.IntegerAttr.get(ir.IntegerType.get_signless(64), array)
    if add:
        o.attributes[ADD_ATTR] = ir.UnitAttr.get()
    return op


def _lanes_below(word_ty, n):
    """Which lanes are below `n`, in each element of a `word_ty`."""
    from mlir.dialects import arith, vector
    from ....contract import machine
    from ....dialect.pytorchsim import LaneIdOp
    lane = LaneIdOp(word_ty, machine.VECTORLANE_SIZE).result
    n = arith.ConstantOp(ir.VectorType(word_ty).element_type, n).result
    return arith.CmpIOp(arith.CmpIPredicate.ult, lane, vector.BroadcastOp(word_ty, n).result).result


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
    zeros. An f32 operand's rows are read as f32 and rounded to bf16, two a word (_packed), as the v6e runs an f32 dot
    at its default precision; the sum stays f32."""
    from mlir.dialects import arith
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
    return _packed(u, [got])


def _packed(u, parts):
    """A register of an operand's rows, one vector of them or the two halves, as the unit's words, f32 ones rounded to
    bf16 (to nearest even)."""
    from mlir.dialects import arith, vector
    n = u.rows // len(parts)
    if isinstance(ir.VectorType(parts[0].type).element_type, ir.F32Type):
        parts = [arith.TruncFOp(ir.VectorType.get([n], ir.BF16Type.get()), x).result for x in parts]
    got = parts[0]
    if len(parts) == 2:
        got = ir.Operation.create(
            "vector.shuffle", results=[ir.VectorType.get([u.rows], ir.VectorType(got.type).element_type)],
            operands=parts, attributes={"mask": ir.DenseI64ArrayAttr.get(list(range(u.rows)))}).results[0]
    return vector.BitCastOp(u.word, got).result


def _single_words(u, bank, at):
    """A whole register of an f32 A's rows at `at` as singles, not rounded: a row a word, so the words of its first
    `u.words` rows, then of the next, each its own vmatmul's."""
    from mlir.dialects import arith
    first = arith.MulIOp(at[1], const_index(u.pack)).result
    vec = ir.VectorType.get([u.words], ir.F32Type.get())
    return [bitcast(transfer_read(vec, bank, [at[0], arith.AddIOp(first, const_index(row)).result],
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


# Where a K tile of the weights is: its bank, its first word there and the word its B starts at (None: the first); the
# bank of the tile after it, how far past this one's first word that one's is, and the word its B starts at.
_KPlace = namedtuple("_KPlace", "bank at base next_bank next_step next_base")


def _k_place(u, k_tile):
    """_KPlace of K tile `k_tile`: an index value or a number, in a chain a number, whose dot and tile there are looked
    up."""
    from mlir.dialects import arith
    if len(u.links) == 1:
        link, k_tile = u.links[0], const_index(k_tile) if isinstance(k_tile, int) else k_tile
        return _KPlace(link.b, arith.MulIOp(k_tile, const_index(u.k_step)).result, link.b_base, link.b, u.k_step,
                       link.b_base)
    (link, tile), (after, next_tile) = divmod(k_tile, u.k_each), divmod(k_tile + 1, u.k_each)
    link, after = u.links[link], u.links[min(after, len(u.links) - 1)]
    return _KPlace(link.b, const_index(tile * u.k_step), link.b_base, after.b, (next_tile - tile) * u.k_step,
                   after.b_base)


def _push_pair(u, n_tile, k_at, n_upper, half, at, live, arrays=(0,), depth=None):
    """One register of a panel's rows at offset `at` into the depth's first or (`half`) second half: the
    vmatprep of the upper N tile (R 2, a pair that has one; none else, so its vmatmuls write the lower columns
    alone), then the vmatpush; `live` rows are B's, the rest zeros. Under a k_bound the rows at and past it are
    zeros: the vmatprep's masked (vmatprep.subr.msk), the vmatpush's register selected (_bounded). Transposed
    weights go by _push_pair_transposed, a twin panel's by _push_pair_twin."""
    from mlir.dialects import arith
    if u.bt:
        for array in arrays:
            _push_pair_transposed(u.wt, n_tile, k_at, half, at, live, array, depth)
        return
    if u.twin:
        _push_pair_twin(u.wt, n_tile, k_at, half, at, live, arrays)
        return
    w, bank, first = u.wt, k_at.next_bank if half else k_at.bank, k_at.at
    if half and k_at.next_step != u.k_step:     # the depth's second half is another dot's tile
        first = arith.AddIOp(first, const_index(k_at.next_step - u.k_step)).result
    base = _past(w.b_base, k_at.next_base if half else k_at.base)
    bound = _rows_live(w, first, at, live) if w.k_bound is not None and live else None
    if w.regs > 1 and n_upper:
        upper = _words(w, bank, _at(n_tile, True, w.b_ext, first, 1, at, base), live)
        if bound is not None:
            left = arith.IndexCastOp(ir.IntegerType.get_signless(64), bound).result
    lower = _words(w, bank, _at(n_tile, False, w.b_ext, first, 1, at, base), live)
    lower = lower if bound is None else _bounded(w, lower, bound)
    for array in arrays:
        if w.regs > 1 and n_upper:
            _on(MxuPrepOp(upper, w.rvl, w.fmt, False) if bound is None
                else MxuPrepMskOp(upper, w.rvl, left, w.fmt), array)
        _on(MxuPushOp(lower, w.rvl, w.fmt, half), array)


def _push_pair_twin(w, n_tile, k_at, half, at, live, arrays):
    """_push_pair of a twin panel: a register of its K tile, for the lower columns in the depth's first half and for the
    upper ones in the second, with zeros for the others."""
    from mlir.dialects import arith
    if half:
        at = at - w.k_step if isinstance(at, int) else arith.SubIOp(at, const_index(w.k_step)).result
    words = _words(w, k_at.bank, _at(n_tile, False, w.b_ext, k_at.at, 1, at, _past(w.b_base, k_at.base)), live)
    if w.k_bound is not None and live:
        words = _bounded(w, words, _rows_live(w, k_at.at, at, live))
    for array in arrays:
        _on(MxuPrepOp(words if half else w.zero, w.rvl, w.fmt, False), array)
        _on(MxuPushOp(w.zero if half else words, w.rvl, w.fmt, half), array)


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
    n_at = arith.MulIOp(const_index(n_tile) if isinstance(n_tile, int) else n_tile,
                        const_index(u.lanes // u.pack)).result
    base = arith.AddIOp(k_at.at, n_at).result
    base = arith.AddIOp(base, const_index(at) if isinstance(at, int) else at).result

    def lanes_of(words, last):
        held = u.below.get(k_rows if last else u.k_lower)
        return words if held is None else arith.SelectOp(held, words, u.zero).result
    if u.regs > 1:
        upper = (lanes_of(_words(u, k_at.next_bank, [const_index(0), arith.AddIOp(
            _past(base, k_at.next_base), const_index(k_at.next_step)).result], live), True) if k_upper else u.zero)
        _on(MxuPrepOp(upper, u.rvl, u.fmt, False), array)
    lower = lanes_of(_words(u, k_at.bank, [const_index(0), _past(base, k_at.base)], live), not k_upper)
    _on(MxuPushXposeOp(lower, u.rvl, u.fmt, half), array)


def _build_input(u, k_tile, m_idx, k_upper, k_rows, latch, m_rows, arrays=(0,), beside=()):
    """One register of `m_rows` rows of A, its input `m_idx` (a number, or an index value): a vmatprep of the upper K
    tile (R 2 only; for a twin panel the lower one's rows of the input `beside`, (input, rows)), then the vmatmul, to each
    of `arrays`, read once; zero past `k_rows`; `latch` makes the staged weights active. Singles (u.singles) are a row a
    word: the register is `u.pack` vmatmuls, each with its vmatprep, the first the one that latches."""
    from mlir.dialects import arith
    span = u.rows // u.pack

    def words_of(words, last):
        held = u.below.get(k_rows if last else u.k_lower)
        return words if held is None else arith.SelectOp(held, words, u.zero).result
    single = u.singles and all(rows == u.rows for rows in (m_rows, *(rows for _, rows in beside)))

    def read(k_up, m_idx=m_idx, m_rows=m_rows):
        if len(u.links) == 1:
            link, tile, upper = u.links[0], k_tile, k_up
        else:
            (link, tile), upper = divmod(k_tile + k_up, u.k_each), False
            link = u.links[link]
        if isinstance(link.a, _PaddedView):
            words = link.a.words(u, _plus(tile, upper), m_idx, single)
        else:
            tile, m = (const_index(x) if isinstance(x, int) else x for x in (tile, m_idx))
            base = _past(link.a_base, u.a_base)
            if link.a_runs is not None:
                registers, gap = link.a_runs
                base = _past(base, arith.MulIOp(arith.DivUIOp(m, const_index(registers)).result, const_index(gap)).result)
            at = _at(tile, upper, link.a_ext, m, span, 0, base)
            words = _single_words(u, link.a, at) if single else [_words(u, link.a, at, m_rows)]
        return [words_of(w, u.twin or k_up == bool(k_upper)) for w in words]
    uppers = None
    if u.regs > 1:
        uppers = (read(False, *beside[0]) if beside and beside[0][1] else read(True) if k_upper and not u.twin else
                  [u.zero] * (u.pack if single else 1))
    fmt = SINGLES if single else u.fmt
    for i, lower in enumerate(read(False)):
        for array in arrays:
            if uppers is not None:
                _on(MxuPrepOp(uppers[i], u.rvl, fmt, True), array)
            _on(MxuMatmulOp(lower, u.rvl, fmt, bool(latch) and not i), array)


def _build_pops(u, n_tile, m_idx, n_upper, first, last, m_rows, n_at, dual=False, array=0, half=0):
    """One vmatmul's rows of `array`, `u.words` f32 (of an int8 dot, int32) at a time (the lower N tile, then
    the upper at R 2 when the pair has one: else its weights held no upper columns, so its vmatmul left none; of a twin
    panel the one N tile, from the `half` of the columns its run of inputs went to), added into C, the epilogue at the
    last; rows past `m_rows` are dropped. `dual`: arrays 0 and 1 hold the two K pairs' sums, which an int32 vpop adds as
    it takes them (vpop.add) and singles are popped from each and added (the v6e's vpop.f32 of each, vadd.f32). A
    generator, a step a vpop (_in_turn)."""
    from mlir.dialects import arith, vector
    int32 = u.fmt == FORMAT_INT8
    sums = {}
    for row in range(0, u.rows, u.words):
        live = max(0, min(u.words, m_rows - row))
        for upper in (False, True)[:u.regs if n_upper else 1]:
            yield
            fmt = FORMAT_INT8 if int32 else POP_SINGLES
            got = bitcast(_on(MxuPopOp(u.word, u.rvl, upper or bool(half), fmt), array, dual and int32).result, u.acc)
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
                held = transfer_read(got.type, u.c, at, u.acc_pad, True)
                if first and u.carried:
                    held.owner.attributes[mm.CARRIED] = ir.UnitAttr.get()
                total = (arith.AddIOp if int32 else arith.AddFOp)(held, got).result
            # The sum's last write to C is left out when nobody reads C but the epilogue, which takes it here.
            if not (last and not u.c_read_after):
                transfer_write(total, u.c, at, True)
            if last and u.body is not None:
                sums.setdefault(upper, []).append(total)
                if row + u.words >= m_rows:
                    u.body.build(sums[upper], u.open[n_at + upper], m_rows,
                                 lambda k, each, pitch, base: _at(n_tile, upper, pitch // each, m_idx, u.rows // each, k,
                                                                  base),
                                 lambda: arith.MulIOp(m_idx, const_index(u.rows)).result)
