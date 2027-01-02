"""lower_convert_layout: each `pytorchsim.convert_layout` becomes a loop over its tiles (or a lane-local copy or a DMA
load), then the loop is fused with the nest that alone writes its source and the one that alone reads its destination
(store-to-load forwarding), then its pushes are issued ahead of the pops over the XLUs. None fits: refused."""

import itertools
import math

from ....dialect import pytorchsim
from ....dialect.pytorchsim import effects_list, view_root
from .pytorchsim_tpu import XluPushOp, XluSetPatternOp
from ....support.bank_layout import (
    bank_layout, bank_offset, bank_view, build_a_scratchpad_alloc, get_rows_per_lane, is_uniform, lane_size,
    row_major, view_lanes)
from ....support.layout_convert import kind_of, lane_shift_of, pairs_of, physical_groups
from ....support.ir_utils import (
    clone_ops, const_index, const_int, elem_bits, eval_affine, funcs, is_memref, loop_bounds, name_of,
    op_of, producer, strides_and_offset, transfer_read, transfer_write, trip_count, walk, zero_of)
from ....support.scratchpad_arguments import slot_of
from ....support.vcix import bitcast, i64 as a64, word_vector
from ....support.vector_loops import build_shuffle
from . import pack
from .lower_in_bank import lower_in_bank
from .units import lane_number
from .xlu import (
    OUTPUT_KEY, QUEUE_KEY, UNITS_KEY, RunsOfRows, XLU_GATHER, XLU_PATTERN, XLU_PERMUTE, XLU_SHUFFLE, as_type,
    build_lanes, build_lane_mask, build_pop, build_pop_rows, build_push_rows, build_row_loop, build_tiles,
    crossing_width, crossing_words, element_from_words, MAPPED, crossings_of, exchanges_ahead, in_words, lane_runs,
    loop_period, output_entries, permute_rate, permute_runs, refuse, register_bits, round_rows, row_at, select_lanes,
    shuffle_tiles, shuffle_words)

import mlir.ir as ir  # noqa: E402

FORBIDS = (pytorchsim.ConvertLayoutOp.OPERATION_NAME,)

MARKERS = FORBIDS

# why a permute's pops each wait on their own push, on the function that holds it
XLU_PIPELINE = "pytorchsim.xlu_pipeline"

FOR, LOAD, STORE, APPLY = "affine.for", "affine.vector_load", "affine.vector_store", "affine.apply"


def run(module, *, subtarget, **_opts):
    """Each convert each bank makes from its own rows, the last first, whose readers then read the one before it; then
    each other, in the order they stand, onto its carrier, a push or a pop a register at most."""
    from ....support.ir_utils import LANES_ATTR, lanes_of_module
    lanes = subtarget.vector_lanes
    per_cycle = lanes_of_module(module) if LANES_ATTR in module.operation.attributes else None
    queue = int(subtarget.cp[QUEUE_KEY]) if QUEUE_KEY in subtarget.cp else None
    converts = [op_of(o) for f in funcs(module) for o in walk(f.operation)
                if name_of(o) == pytorchsim.ConvertLayoutOp.OPERATION_NAME]
    cap = output_entries(subtarget) if converts else None
    units = int(subtarget.cp.get(UNITS_KEY, 1))
    ahead = exchanges_ahead(subtarget) if converts else 1
    across = [op for op in reversed(converts) if not _lower_in_bank(op, lanes, subtarget.vlen_bits)]
    for op in reversed(across):
        _rewrite(op, lanes, subtarget.vlen_bits, per_cycle, cap, queue, units,
                 ahead)
    return module


def _lower_in_bank(op, lanes, vlen):
    """A convert from a UNIFORM buffer, which every lane holds, is each lane's copy from its own bank
    when it writes each destination row it writes in every lane the destination holds there: True, and it is gone."""
    if get_rows_per_lane(op.operands[0], lanes) is None:
        _convert_through_a_buffer(op, 0, lanes, vlen)
    if not _is_packed(op.operands[1], lanes):
        _convert_through_a_buffer(op, 1, lanes, vlen)
    return lower_in_bank(op, lanes, vlen)


def _rewrite(op, lanes, vlen, per_cycle, cap, queue, units, ahead):
    """A convert that is no copy within the banks, as one move of the cross-lane unit; a buffer it leaves without users
    goes."""
    from .xlu import choose_mode
    kind = kind_of(op)
    if not _is_packed(op.operands[0], lanes):
        _convert_through_a_buffer(op, 0, lanes, vlen)
    src, dst = op.operands[0], op.operands[1]
    s_shape, d_shape = list(src.type.shape), list(dst.type.shape)
    pairs = pairs_of(op, kind, lanes)
    src_uniform = is_uniform(src)
    modes = {"modes": (XLU_PERMUTE,)} if _is_narrow(dst, lanes) else \
        {"modes": (XLU_PERMUTE, XLU_SHUFFLE)} if "into_window" in op.attributes or lane_shift_of(op) else {}
    chosen = choose_mode(pairs, s_shape, d_shape, lanes, src_uniform, **modes)
    if chosen is None:
        raise NotImplementedError(f"a {kind} convert_layout no XLU move carries: {op}")
    if not src_uniform and len(op.operands) == 2 and _absorbed_into_its_load(
            op, _move_cost(chosen, src, dst, lanes, len(pairs), per_cycle, units)):
        return
    roots = {view_root(v) for v in (src, dst)}
    if not src_uniform and len(op.operands) == 2 and not _is_narrow(dst, lanes) and lower_in_bank(op, lanes, vlen):
        for root in roots:
            _erase_unused(root)
        return
    mode, plan = chosen
    if len(op.operands) > 2 and not _is_one_round_a_row(pairs):
        raise NotImplementedError(f"a window whose rows hold a pad and take more than one round each: {op}")
    _lower_one_xlu_move(op.operation, mode, [tuple(r) for r in plan], lanes, vlen, cap, queue, units, ahead)
    for root in roots:
        _erase_unused(root)


def _is_one_round_a_row(pairs):
    """Whether each destination row of the PairTable `pairs` takes elements of one source row."""
    import numpy as np
    _, s_row, _, d_row = pairs.cols
    return np.unique(np.stack((d_row, s_row)), axis=1).shape[1] == np.unique(d_row).size


def _keeps_lanes(op, lanes):
    """Whether `op` leaves lanes of the rows it writes as they were: its destination is a window, or a view of fewer lanes
    than its buffer has."""
    return "into_window" in op.attributes or _is_narrow(op.operands[1], lanes)


def _is_narrow(v, lanes):
    """Whether `v` is a view of fewer lanes than its buffer has: a permute alone masks the buffer's other lanes."""
    return min(view_lanes(v) or lanes, lanes) < _lanes_held(v, lanes)


def _lanes_held(v, lanes):
    """How many of `lanes` the buffer that `v` is, or is a view of, has elements in."""
    return min(lane_size(v) or lanes, lanes)


def _is_packed(v, lanes):
    """Whether `v` starts at a row known here and a lane's elements of it lie as a buffer of its shape has them: a lane
    axis of one lane round has no step within a lane."""
    shape = list(ir.MemRefType(v.type).shape)
    strides, offset = strides_and_offset(v)
    return offset != ir.ShapedType.get_dynamic_stride_or_offset() and all(
        n <= (lanes if k == 0 else 1) or s == packed
        for k, (n, s, packed) in enumerate(zip(shape, strides, row_major(shape))))


def _convert_through_a_buffer(op, k, lanes, vlen):
    """`op`, whose source (`k` 0) or destination (1) is a strided view, converts from or into a buffer of its shape, and
    each lane copies its rows between that and the view, a register at a time; the buffer of a destination of which
    `op` keeps lanes (_keeps_lanes) holds the view's rows first."""
    from mlir.dialects import affine, memref
    func, view = op.operation, op.operands[k]
    while name_of(func) != "func.func":
        func = op_of(func.parent)
    ty = ir.MemRefType(view.type)
    keeps, shape = k == 1 and _keeps_lanes(op, lanes), list(ty.shape)
    buffer = build_a_scratchpad_alloc(func, [max(shape[0], _lanes_held(view, lanes)) if keeps else shape[0], *shape[1:]],
                                      ty.element_type)
    trips = [-(-ty.shape[0] // lanes), *ty.shape[1:]]
    run = trips[-1] if len(trips) > 1 and strides_and_offset(view)[0][-1] == 1 else 1
    width = math.gcd(run, vlen // register_bits(ty.element_type))
    identity = ir.AffineMapAttr.get(ir.AffineMap.get_identity(len(trips)))

    def copy(held, to, at=()):
        if len(at) == len(trips):
            row = affine.AffineVectorLoadOp(ir.VectorType.get([width], ty.element_type), held, at, identity).result
            affine.AffineVectorStoreOp(row, to, at, identity)
            return
        loop = affine.AffineForOp(0, trips[len(at)], width if len(at) == len(trips) - 1 else 1)
        with ir.InsertionPoint(loop.body):
            copy(held, to, [*at, loop.induction_variable])
            affine.AffineYieldOp([])
    with op.operation.location:
        if k == 0 or keeps:
            with ir.InsertionPoint(op.operation):
                copy(view, buffer)
        if k == 1:
            with ir.InsertionPoint.after(op.operation):
                copy(buffer, view)
        with ir.InsertionPoint(op.operation):
            op.operation.operands[k] = buffer if list(buffer.type.shape) == shape else memref.subview(
                buffer, [0] * len(shape), shape, [1] * len(shape))


def _move_cost(chosen, src, dst, lanes, moved, per_cycle, units):
    """The unit's ideal cycles for the move, from the subtarget's cp keys: a tile through the move stages at
    xlu.permute_rate, a shuffle's after a pattern each and its last popped; an exchange's elements over the lanes a cycle.
    The core's own instructions around the pushes and pops are not counted (#291). None when a fact is unsaid."""
    from ....contract import machine
    mode, plan = chosen
    if mode not in (XLU_PERMUTE, XLU_SHUFFLE):
        return None if per_cycle is None else -(-moved // per_cycle)
    t, elt = machine.subtarget(), ir.MemRefType(src.type).element_type
    rate, (crossings, _) = permute_rate(t, elt), crossings_of(elem_bits(elt))
    if rate is None or not crossings:
        return None
    latency, width = rate
    if mode == XLU_SHUFFLE:
        tiles = [shuffle_words(rows, elt, t.vlen_bits) for _, by, _, n in plan
                 for _, rows in shuffle_tiles(n, by, elt, t.vlen_bits)]
        pushed = sum(1 + -(-n // width) for n in tiles)
        return latency + 1 + crossings * -(-pushed // units) + -(-tiles[-1] // width)
    runs = permute_runs(plan, _lanes_held(dst, lanes), t.vlen_bits // register_bits(elt))
    return latency + 1 + crossings * sum(-(-n // math.gcd(w, width)) + -(-n // w)
                                         for _, (*_, n), w, _ in runs)


def _absorbed_into_its_load(op, move_cost):
    """The copy done by the one plain DMA load that fills its source, restated into its destination
    (renumbered_per_axis), when that load's extra chunks at dma_load_latency_cycles each cost less
    than the move; True when it was. The source buffer and its load go."""
    from mlir.ir import InsertionPoint, Operation
    from ....contract import machine
    from ....support.descriptor import read_delinearization, contiguous_ranges
    from ....support.ir_utils import int_array, producer
    latency = machine.subtarget().dma_load_latency_cycles
    src, dst = op.operands[0], op.operands[1]
    groups = physical_groups(op)
    load = _sole_plain_load(op) if groups is not None else None
    if move_cost is None or latency is None or load is None:
        return False
    try:
        restated = pytorchsim.renumbered_per_axis(load, groups, list(src.type.shape))
    except NotImplementedError:
        return False
    attrs = {k: v for k, v in dict(dict(load.attributes.items()), **restated).items() if v is not None}
    operands = list(load.operands)
    operands[2] = dst
    with InsertionPoint(op):
        new = Operation.create(pytorchsim.TransferOp.OPERATION_NAME, operands=operands,
                               attributes=attrs)
    cut, shape = read_delinearization(new) or {}, list(dst.type.shape)
    stride = list(int_array(new.attributes["dram_strides"]))
    chunks = math.prod(len(contiguous_ranges(basis, shape[d], stride[d])) for d, basis in cut.items())
    if (chunks - 1) * latency >= move_cost:
        new.erase()
        return False
    alloc = producer(src)
    load.operation.erase()
    op.operation.erase()
    if not list(alloc.results[0].uses):
        alloc.operation.erase()
    return True


_LOAD_ONLY = ("delinearize", "gather_dim", "chunk_sizes", "dyn_stride_axes", "offset_stride", "subview")


def _sole_plain_load(op):
    """The DMA load that is the only writer of the copy's fresh source, before it in its block, with no
    cut, index tile or run-time stride (a mask renumbers or refuses); None for any other source."""
    from ....support.ir_utils import producer
    src = op.operands[0]
    if name_of(producer(src)) != "memref.alloc":
        return None
    users = [_operation(u.owner) for u in src.uses]
    loads = [u for u in users if name_of(u) == pytorchsim.TransferOp.OPERATION_NAME]
    rest = [u for u in users if name_of(u) != pytorchsim.TransferOp.OPERATION_NAME]
    if len(loads) != 1 or len(rest) != 1 or rest[0] != op.operation:
        return None
    load = loads[0]
    if (load.operands[2] != src or not pytorchsim.is_load(load)
            or any(a in load.attributes for a in _LOAD_ONLY) or any(
                pytorchsim.operand_number(load, a) != pytorchsim.operand_number(load, b)
                for a, b in (("gather_indices", "bounds"), ("dyn_strides", "dyn_offset_stride")))
            or pytorchsim.operand_number(load, "dyn_offset_stride") != len(load.operands)
            or load.block != op.operation.block):
        return None
    order = [_operation(o) for o in op.operation.block.operations]
    at = lambda o: next(k for k, x in enumerate(order) if x == o)
    return load.opview if at(load) < at(op.operation) else None


def _operation(x):
    return getattr(x, "operation", x)


def _lower_one_xlu_move(move, mode, plan, lanes, vlen, cap, queue=None, units=1, ahead=1):
    """`move`, a convert_layout, as the XLU move `mode`'s pushes and pops, by `plan`'s rounds. A permute's results, a slot
    an element, have at most `cap` slots (OUTPUT_KEY) under way, on the first XLU, whose pattern it sets; an exchange's,
    a slot a lane, lets each of `units` XLUs, taken in turn, run `ahead` tiles before its pops, a shuffle's, a register
    of slots, as many as `cap` holds."""
    if mode == XLU_GATHER:
        return _xlu_all_gather(move, mode, plan, lanes, vlen, units, ahead)
    if mode == XLU_PERMUTE:
        return _xlu_permute(move, mode, plan, lanes, vlen, cap, queue)
    src, dst = move.operands[0], move.operands[1]
    if not _xlu_end_is_contiguous(src, lanes) or not _xlu_end_is_contiguous(
            dst, lanes):
        return refuse(
            mode, move, "a lane's rows of one end of this move are not evenly "
            "spaced, so the bank has no single step to walk")
    if mode == XLU_SHUFFLE:
        elt = ir.MemRefType(src.type).element_type
        every_lane = len(move.operands) > 2 or not any(by[3] for _, by, *_ in plan)
        beside = (find_producer(move) if _pushes_rows_in_turn([by for _, by, *_ in plan]) else None,
                  find_consumer(move) if every_lane else None)
        widths = [nest.width for nest in beside if nest is not None]
        plan = [((s + k * by[0], lane + k * by[1]), by, d + k, 1, rows, rows)
                for (s, lane), by, d, n in plan for k, rows in shuffle_tiles(n, by, elt, vlen, widths)]
        ahead = max(1, cap // max(shuffle_words(p[4], elt, vlen) for p in plan))
    _build_exchanges(move, mode, plan, lanes, vlen, units, ahead)
    move.erase()
    return True


def _xlu_all_gather(move, mode, plan, lanes, vlen, units, ahead):
    """Every pass reads a row of the source and takes the lanes' values of it, `step` apart; together they fill a lane
    round of the destination, and one of more lane rounds repeats it."""
    src, dst = move.operands[0], move.operands[1]
    n = None if is_uniform(src) else view_lanes(src)
    if n is None or (n > lanes and n % lanes) or lane_size(dst) is None:
        return refuse(mode, move, "the shapes are not the unit's")
    per, elt = min(n, lanes), ir.MemRefType(src.type).element_type
    with ir.InsertionPoint(move):
        src_bank, dst_bank = bank_view(src, lanes), bank_view(dst, lanes)
    rounds = ir.MemRefType(src_bank.type).shape[1]
    trips, step = len(plan), plan[0][2]
    if any(not 0 <= s_at < rounds for s_at, _, _ in plan) or sorted(
            d_at + step * lane for _, d_at, _ in plan for lane in range(per)) != list(range(trips * per)):
        return refuse(
            mode, move, f"the passes over {rounds} rows a lane, {per} values each, do not fill a run of the "
            f"destination once")
    lane_round = trips * per
    lane_rounds, rest = divmod(ir.MemRefType(dst_bank.type).shape[1], lane_round)
    if rest or not lane_rounds:
        return refuse(
            mode, move, "a lane would not end up with the whole tile")
    _build_exchanges(move, mode, [(s_at, 1, d_at, step, 1, per) for s_at, d_at, _ in plan], lanes, vlen, units,
                     ahead)
    if lane_rounds > 1:
        with ir.InsertionPoint(move):
            _copy_first_lane_round(dst_bank, lane_round, lane_rounds, elt, vlen)
    move.erase()
    return True


def _copy_first_lane_round(bank, lane_round, lane_rounds, elt, vlen):
    """Every lane round of a gathered destination past the first is the first again: each lane
    copies its own first `lane_round` rows `laps - 1` times deeper, a register at a time; `w`
    divides `lane_round`, so no access leaves the bank."""
    import math
    w = math.gcd(lane_round, vlen // register_bits(elt))
    ty = ir.VectorType.get([w], elt)

    def rows(i):
        v = transfer_read(ty, bank, [const_index(0), row_at(0, i, w)], zero_of(elt), True)
        for k in range(1, lane_rounds):
            transfer_write(v, bank, [const_index(0), row_at(k * lane_round, i, w)], True)
    build_row_loop(lane_round // w, rows)


def _xlu_permute(move, mode, rounds, lanes, vlen, cap, queue=None):
    """The move's rounds, each a push of rows and the pop that answers it, every push before the
    first pop: the unit's input queue drains into its stages with no pop, and it answers in order.
    A push is a tile of its own, its result a slot an element pushed, so a pop waits for no push behind its own.
    Where the pushes are more than `cap` (the output queue's slots) elements they go in batches of at
    most `cap`: whole entries together, else an entry's trips of a sweep, its words, its rows, each
    batch's pops before the next one's pushes. Narrow elements that cross together go as 32-bit words, a slot
    a word (xlu.in_words).
    Each run of rounds that shares a pattern sets it once (xlu_set_pattern) before its pushes, which
    take it as they issue. A push takes a register of the element's rows; the lane numbers behind the
    pattern and the lanes a round writes are i64, at most `lane_reg` rows of them made. With no queue
    stated each pop follows its push, and the function says why on XLU_PIPELINE."""
    from mlir.dialects import arith
    src, dst = move.operands[0], move.operands[1]
    if not _xlu_end_is_contiguous(src, lanes) or not _xlu_end_is_contiguous(
            dst, lanes):
        return refuse(
            mode, move, "a lane's rows of one end are not evenly spaced")
    elt = ir.MemRefType(src.type).element_type
    bits = elem_bits(elt)
    crossings, why = crossings_of(bits)
    if not crossings:
        return refuse(mode, move, why)
    i64 = ir.IntegerType.get_signless(64)


    with ir.InsertionPoint(move):
        src_bank = bank_view(src, lanes)
        dst_bank = bank_view(dst, lanes)
    others = move.operands[2] if len(move.operands) > 2 else None
    depth = ir.MemRefType(dst_bank.type).shape[1]
    row = _lanes_held(dst, lanes)
    if not rounds or any(not 0 <= round_rows(r)[1] < depth for r in rounds):
        return refuse(
            mode, move, "no rounds, or a round writes a destination row the bank "
            "does not have")
    src_rows_per_lane = ir.MemRefType(src_bank.type).shape[1]
    if any(not 0 <= round_rows(r)[0] < src_rows_per_lane for r in rounds):
        return refuse(
            mode, move, "a round reads a source row the bank does not have")
    if bits < pack.WORD_BITS and pack.whole_words(src_bank) and pack.whole_words(dst_bank) and (
            words := in_words(rounds, pack.WORD_BITS // bits)):
        with ir.InsertionPoint(move):
            src_bank, dst_bank = pack.pack(src_bank, move), pack.pack(dst_bank, move)
        rounds, bits, elt = words, pack.WORD_BITS, ir.IntegerType.get_signless(pack.WORD_BITS)

    i32_ty = ir.IntegerType.get_signless(32)

    def cast(v, ty):
        return v if v.type == ty else bitcast(v, ty)

    def rvl_of(w):
        return arith.ConstantOp(i64, a64(w)).result

    def splat(k, w):
        ty = ir.VectorType.get([w], i64)
        return arith.ConstantOp(
            ty, ir.DenseElementsAttr.get_splat(ty, a64(k))).result

    from mlir.dialects import vector
    with ir.InsertionPoint(move):
        rvl1 = rvl_of(1)
        pad = zero_of(elt)
        at_width = {}

        def _get_lane_number(w):
            if w not in at_width:
                at_width[w] = lane_number(rvl1 if w == 1 else rvl_of(w), w)
            return at_width[w]

        def vec(k, w):
            """`k` in each of `w` rows: a constant, or an i64 a sweep made."""
            if isinstance(k, int):
                return splat(k, w)
            return vector.BroadcastOp(ir.VectorType.get([w], i64), k).result

        def owns(lo, hi, every, w):
            """The lanes this round writes -- lo, lo + every, ... -- in each of `w` rows."""
            lane = at_width[w]
            keep = arith.CmpIOp(arith.CmpIPredicate.slt, lane, vec(hi, w)).result
            if not (isinstance(lo, int) and not lo):
                keep = arith.AndIOp(keep, arith.CmpIOp(
                    arith.CmpIPredicate.sge, lane, vec(lo, w)).result).result
            if every == 1:
                return keep
            off = (lane if isinstance(lo, int) and not lo
                   else arith.SubIOp(lane, vec(lo, w)).result)
            return arith.AndIOp(keep, arith.CmpIOp(
                arith.CmpIPredicate.eq, arith.RemSIOp(off, splat(every, w)).result,
                splat(0, w)).result).result

        def one_round(mul, add, div, lo, hi, every, part, si, di, w, h):
            """`w` rows from source row `si` and the pattern they share, in ONE push, and the pop
            that answers them into row `di` -- the push, the pop or both, as `stage` says."""
            if stage[0] != "pop":
                push_round(w, si, h)
            if stage[0] != "push":
                pop_round(owns(lo, hi, every, min(w, lane_reg)) if part else None, di, w, h)

        def set_pattern(mul, add, div, w):
            """Each lane's source lane, `(lane * mul + add) / div`, in `w` entries: the pattern
            every push after it takes, entry i mod `w` for element i, so any width serves."""
            idx = at_width[w]
            if mul != 1:
                idx = arith.MulIOp(idx, splat(mul, w)).result
            if not isinstance(add, int) or add:
                idx = arith.AddIOp(idx, vec(add, w)).result
            if div != 1:
                idx = arith.DivSIOp(idx, splat(div, w)).result
            set_lanes(idx, w)

        def set_lanes(idx, w):
            lanes_of = arith.TruncIOp(ir.VectorType.get([w], i32_ty), idx).result
            XluSetPatternOp(lanes_of, rvl1 if w == 1 else rvl_of(w))

        def set_mapped(src_of, w):
            """A MAPPED round's pattern: `lane ^ x` when that is every written lane's source,
            else each run's `(lane * mul + add) / div` on its lanes, a lane past the machine's
            (which reads nothing) on the others."""
            lane = at_width[w]
            written = [k for k, s in enumerate(src_of) if s >= 0]
            x = src_of[written[0]] ^ written[0]
            if all(src_of[k] == k ^ x for k in written):
                return set_lanes(arith.XOrIOp(lane, splat(x, w)).result if x else lane, w)
            idx = splat(lanes, w)
            for lo, hi, every, mul, add, div in lane_runs(src_of):
                v = lane if mul == 1 else arith.MulIOp(lane, splat(mul, w)).result
                v = arith.AddIOp(v, splat(add, w)).result if add else v
                v = arith.DivSIOp(v, splat(div, w)).result if div != 1 else v
                idx = arith.SelectOp(owns(lo, hi, every, w), v, idx).result
            set_lanes(idx, w)

        def written_mask(src_of, w):
            """The lanes a MAPPED round writes, or None when it writes every lane of the row."""
            if all(s >= 0 for s in src_of[:row]):
                return None
            mask = None
            for lo, hi, every, *_ in lane_runs([k if s >= 0 else -1 for k, s in enumerate(src_of)]):
                m = owns(lo, hi, every, w)
                mask = m if mask is None else arith.OrIOp(mask, m).result
            return mask

        def build_mapped(src_of, runs, hs):
            """A MAPPED group: its pattern set once for every word `hs` of the element, then each
            run's rows a register a push and a pop."""
            if stage[0] != "pop":
                set_mapped(src_of, min(max(w for *_, w in runs), lane_reg))

            def one(si, di, w, h):
                if stage[0] != "pop":
                    push_round(w, si, h)
                if stage[0] != "push":
                    pop_round(written_mask(src_of, min(w, lane_reg)), di, w, h)
            for h in hs:
                for s0, ss, d0, ds, n, w in runs:
                    build_row_loop(n // w, lambda i, s0=s0, ss=ss, d0=d0, ds=ds, w=w, h=h:
                                   one(row_at(s0, i, w * ss), row_at(d0, i, w * ds), w, h))
                    if n % w:
                        k = n - n % w
                        one(past(s0, k * ss), past(d0, k * ds), n % w, h)

        def push_round(w, si, h):
            wide = ir.VectorType.get([w], elt)
            wide_w = word_vector(wide)
            rvl = rvl1 if w == 1 else rvl_of(w)
            v = transfer_read(wide, src_bank, [const_index(0), si], pad, True)
            XluPushOp(crossing_words(cast(v, wide_w), bits)[h], rvl, mode, last=True)

        def pop_round(mask, di, w, h):
            """Row `di` on from the unit, in the lanes `mask` holds: a lane's entries of it are alike, so those of the
            rows it was made for repeat over `w`."""
            wide = ir.VectorType.get([w], elt)
            wide_w = word_vector(wide)
            got = build_pop(w, bits, vlen, mode)
            there = (cast(transfer_read(wide, dst_bank, [const_index(0), di],
                                        pad, True), wide_w) if h else None)
            got = element_from_words(got, h, bits, wide_w, there)
            made = w if mask is None else ir.VectorType(mask.type).shape[0]
            if made < w:
                mask = build_shuffle(mask, ir.VectorType(mask.type).element_type, [k % made for k in range(w)], None)
            got, mask = select_lanes(mask, cast(got, wide), others)
            transfer_write(got, dst_bank, [const_index(0), di], True, mask)

        per_reg = vlen // register_bits(elt)
        lane_reg = vlen // 64
        plan, by_map = [], {}
        for pattern, (s0, ss, d0, ds, n), w, part in permute_runs(rounds, row, per_reg):
            if pattern[0] == MAPPED:
                by_map.setdefault(pattern[1], []).append((s0, ss, d0, ds, n, w))
                continue
            mul, add, lo, hi, div, every = pattern
            plan.append(((mul, div, every, ss, ds, n, w, part), (add, lo, hi, s0, d0)))
        mapped = list(by_map.items())
        for (*_, n, w, _part), _start in plan:
            for x in {min(w, lane_reg), min(n % w, lane_reg)} - {0}:
                _get_lane_number(x)
        for _src_of, runs in mapped:
            for *_, n, w in runs:
                for x in {min(w, lane_reg), min(n % w, lane_reg)} - {0}:
                    _get_lane_number(x)
            _get_lane_number(min(max(w for *_, w in runs), lane_reg))
        def sweep_at(g, base, k):
            """`base + g * k` for sweep `g` -- the int itself outside a sweep, so a round that is
            not one emits exactly what it did."""
            if g is None:
                return base
            if not k:
                return const_index(base) if isinstance(base, int) else base
            return row_at(base, g, k)

        def i64_at(g, base, k):
            """`base + g * k` for sweep `g` as an i64 made inside the loop -- the pattern's `add`
            and the round's lanes."""
            if g is None or not k:
                return base
            got = arith.IndexCastOp(i64, g).result
            if k != 1:
                got = arith.MulIOp(got, rvl_of(k)).result
            if not isinstance(base, int):
                return arith.AddIOp(got, base).result
            return arith.AddIOp(got, rvl_of(base)).result if base else got

        def past(base, k):
            """Row `base + k`, `base` an int or a value."""
            if isinstance(base, int):
                return const_index(base + k)
            return base if not k else arith.AddIOp(base, const_index(k)).result

        def build_rows(shape, now, hs):
            """One entry's rows at the starts `now`, its pattern set once for every word `hs` of the
            element: a vector of rows per round where they run on, and the rows left over."""
            mul, div, every, ss, ds, n, w, part = shape
            add, lo, hi, si, di = now
            if stage[0] != "pop":
                set_pattern(mul, add, div, min(w, lane_reg))
            for h in hs:
                build_row_loop(n // w, lambda i, h=h: one_round(
                    mul, add, div, lo, hi, every, part, row_at(si, i, w * ss), row_at(di, i, w * ds),
                    w, h))
                if n % w:
                    k = n - n % w
                    one_round(mul, add, div, lo, hi, every, part, past(si, k * ss),
                              past(di, k * ds), n % w, h)

        def nest(shape, now, dims, hs):
            """The loops of a sweep, outer first, each moving the starts by its steps."""
            if not dims:
                return build_rows(shape, now, hs)
            (m, steps), inner = dims[0], dims[1:]

            def sweep(g):
                nest(shape, [i64_at(g, x, k) for x, k in zip(now[:3], steps[:3])]
                     + [sweep_at(g, x, k) for x, k in zip(now[3:], steps[3:])], inner, hs)
            build_row_loop(m, sweep)

        sweeps = _get_sweeps(plan)
        why = f"the subtarget states no {QUEUE_KEY}" if queue is None else None
        stage = [None]

        if why:
            func = move.operation.parent
            while func is not None and func.name != "func.func":
                func = func.parent
            if func is not None:
                func.attributes[XLU_PIPELINE] = ir.StringAttr.get(why)
            stage[0] = "both"
            for shape, start, dims in sweeps:
                nest(shape, list(start), dims or ((1, (0,) * len(start)),), range(crossings))
            for src_of, runs in mapped:
                build_mapped(src_of, runs, range(crossings))
            move.erase()
            return True

        def batch(build):
            """`build`'s pushes, then its pops: one batch."""
            for st in ("push", "pop"):
                stage[0] = st
                build()

        def moved(now, g, steps):
            return ([i64_at(g, x, k) for x, k in zip(now[:3], steps[:3])]
                    + [sweep_at(g, x, k) for x, k in zip(now[3:], steps[3:])])

        def trips(m, k, now, steps, body):
            """`m` trips of `body` at the starts `now` moved `steps` a trip, `k` trips a batch: a batch's starts are made
            once and its trips count from them, so that an unrolled trip is a constant away."""
            def chunk(first, n):
                batch(lambda: build_row_loop(n, lambda i: body(moved(first, i, steps))))
            build_row_loop(m // k, lambda j: chunk(moved(now, j, [k * x for x in steps]), k))
            if m % k:
                chunk(moved(now, const_index(m - m % k), steps), m % k)

        def rows(n, w, ss, ds, s0, d0, build):
            """`n` rows from `s0` and `d0`, `ss` and `ds` apart, `w` a push, in batches of at most `cap`
            elements: `build(n, s0, d0)` a batch."""
            c = cap // w * w
            if not c:
                return refuse(mode, move, f"a push of {w} elements is more than the {cap} slots of the "
                                          f"output queue ({OUTPUT_KEY})")
            build_row_loop(n // c, lambda j: batch(lambda: build(c, row_at(s0, j, c * ss), row_at(d0, j, c * ds))))
            if n % c:
                k = n - n % c
                batch(lambda: build(n % c, past(s0, k * ss), past(d0, k * ds)))

        def split(shape, now, dims, hs):
            """One entry's sweep in batches of at most `cap` elements."""
            *_, ss, ds, n, w, _part = shape
            size = n * len(hs) * math.prod(m for m, _ in dims)
            if size <= cap:
                return batch(lambda: nest(shape, now, dims, hs))
            if dims:
                (m, steps), inner = dims[0], dims[1:]
                if size // m <= cap:
                    return trips(m, cap // (size // m), now, steps, lambda starts: nest(shape, starts, inner, hs))
                return build_row_loop(m, lambda g: split(shape, moved(now, g, steps), inner, hs))
            if len(hs) > 1:
                for h in hs:
                    split(shape, now, dims, [h])
                return
            add, lo, hi, si, di = now
            rows(n, w, ss, ds, si, di, lambda k, s, d: build_rows(shape[:5] + (k,) + shape[6:],
                                                                (add, lo, hi, s, d), hs))

        def split_mapped(src_of, runs, hs):
            if sum(n for *_, n, _w in runs) * len(hs) <= cap:
                return batch(lambda: build_mapped(src_of, runs, hs))
            for h in hs:
                for s0, ss, d0, ds, n, w in runs:
                    if n <= cap:
                        batch(lambda: build_mapped(src_of, [(s0, ss, d0, ds, n, w)], [h]))
                    else:
                        rows(n, w, ss, ds, s0, d0, lambda k, s, d: build_mapped(src_of, [(s, ss, d, ds, k, w)], [h]))

        units = [(n * crossings * math.prod(m for m, _ in dims or ()),
                  lambda shape=shape, start=start, dims=dims: nest(
                      shape, list(start), dims or ((1, (0,) * len(start)),), range(crossings)),
                  lambda shape=shape, start=start, dims=dims: split(shape, list(start), dims, range(crossings)))
                 for shape, start, dims in sweeps for n in [shape[5]]]
        units += [(sum(n for *_, n, _w in runs) * crossings,
                   lambda src_of=src_of, runs=runs: build_mapped(src_of, runs, range(crossings)),
                   lambda src_of=src_of, runs=runs: split_mapped(src_of, runs, range(crossings)))
                  for src_of, runs in mapped]
        held = []
        for size, whole, cut in units + [(None, None, None)]:
            if held and (size is None or size > cap or sum(s for s, _ in held) + size > cap):
                batch(lambda held=held: [build() for _, build in held])
                held = []
            if size is None:
                break
            if size > cap:
                cut()
            else:
                held.append((size, whole))

    move.erase()
    return True


def _xlu_end_is_contiguous(v, lanes):
    return get_rows_per_lane(v, lanes) is not None


def _get_sweeps(plan):
    entries = [(shape, tuple(start), ()) for shape, start in plan]
    while True:
        groups = []
        for shape, start, dims in entries:
            if groups and groups[-1][0] == shape and groups[-1][2] == dims:
                g = groups[-1]
                steps = g[4] if g[3] > 1 else tuple(b - a for a, b in zip(g[1], start))
                if start == tuple(a + k * g[3] for a, k in zip(g[1], steps)):
                    g[3], g[4] = g[3] + 1, steps
                    continue
            groups.append([shape, start, dims, 1, None])
        folded = [(sh, st, d if m == 1 else ((m, k),) + d) for sh, st, d, m, k in groups]
        if len(folded) == len(entries):
            return folded
        entries = folded


def _build_exchanges(move, mode, passes, lanes, vlen, units, ahead):
    """`move` as a loop over its tiles, one a pass, (source row, its step, destination row, its step, rows in, rows
    out), and word of the element, the nests beside it fused in, its pushes `ahead` tiles ahead of the pops
    on the XLUs in turn. An exchange's result is a slot a lane: those past a pass's rows are popped unread, so that the
    XLU's next pops take the next tile's. A shuffle's source row and step are tuples (shuffle_runs), its result is a
    slot a row, and its runs of as many tiles each, which differ in their steps alone, take turns."""
    from mlir.dialects import arith
    src, dst = move.operands[0], move.operands[1]
    elt = ir.MemRefType(src.type).element_type
    bits = elem_bits(elt)
    crossings, why = crossings_of(bits)
    if not crossings:
        return refuse(mode, move, why)
    i64 = ir.IntegerType.get_signless(64)
    per_reg, a_pop = vlen // register_bits(elt), vlen // crossing_width(bits)
    producer, consumer = _find_nests_to_fuse(move, passes, lanes, units, ahead) if crossings == 1 else (None, None)
    shuffles, others = mode == XLU_SHUFFLE, move.operands[2] if len(move.operands) > 2 else None

    def group(rows, width=None):
        """The vector `rows` rows cross at a time, `width` of them if said."""
        return ir.VectorType.get([width or math.gcd(rows, per_reg)], elt)

    with ir.InsertionPoint(move if consumer is None else consumer.op):
        src_bank, dst_bank, pad = bank_view(src, lanes), bank_view(dst, lanes), zero_of(elt)
        if consumer is not None and consumer.before:
            consumer.start()
        runs = [list(run) for _, run in itertools.groupby(passes, lambda p: (p[1], *p[3:]))]
        if shuffles and len({(len(run), *run[0][3:]) for run in runs}) == 1:
            runs = [[p for turn in zip(*runs) for p in turn]]
        for passes in runs:
            _, s_step, _, d_step, rows, wide = passes[0]
            tiles, tiles_per_iteration = _get_tiles(move, passes, producer, consumer, units)
            in_ty = group(s_step.run if isinstance(s_step, RunsOfRows) else rows,
                          rows if shuffles else producer and producer.width)
            words = shuffle_words(rows, elt, vlen) if shuffles else rows
            crossed = bits * rows // words

            def words_of(ty):
                """What the rows `ty` cross as."""
                return ir.VectorType.get([ty.shape[0] * words // rows], ir.IntegerType.get_signless(crossed))
            in_rvl = arith.ConstantOp(i64, a64(words_of(in_ty).shape[0])).result
            run = d_step.run if isinstance(d_step, RunsOfRows) else wide
            alone = wide if shuffles else math.gcd(run, a_pop) if crossings == 1 else None
            out_ty = group(run, consumer.width if consumer else alone)
            masks = {k: build_lane_mask(k, wide if others is None else words)
                     for k in dict.fromkeys(p[1][3] for p in passes)} if shuffles else {}
            for h in range(crossings):
                def push(at, unit, step=s_step):
                    def emit(word, rvl, last):
                        XluPushOp(word, rvl, mode, unit=unit or None, last=last or None)
                    if shuffles:
                        *at, lane = at
                        XluPushOp(build_lanes(lane, *step[1:3], words), in_rvl, XLU_PATTERN, unit=unit or None)
                    if producer is None:
                        at, by = (at[0], step[0]) if shuffles else (at, step)
                        return build_push_rows(src_bank, at, by, rows, in_ty, words_of(in_ty), in_rvl, h, crossed,
                                               emit, pad)
                    for k, v in enumerate(producer.forward_store(at), 1):
                        word = crossing_words(as_type(v, words_of(in_ty)), crossed)[h]
                        emit(word, in_rvl, k * producer.width == rows)

                def pop(turn):
                    def emit(n, unit):
                        return build_pop(n, crossed, vlen, mode, unit)
                    if consumer is None:
                        turn = [(at, unit, masks[step[0][3]] if step else None) for at, unit, *step in turn]
                        build_pop_rows(dst_bank, turn, d_step, wide, out_ty, words_of(out_ty), h, crossed, crossings,
                                       emit, pad, others)
                    else:
                        mask = masks[s_step[3]] if shuffles else None
                        for at, unit, *_ in turn:
                            consumer.forward_pop(at, wide // consumer.width, lambda: as_type(select_lanes(
                                mask, element_from_words(emit(words_of(out_ty).shape[0], unit), h, crossed,
                                                         words_of(out_ty)), others)[0], out_ty))
                    for at in range(wide, wide if shuffles else lanes, a_pop):
                        for _, unit, *_ in turn:
                            emit(min(a_pop, lanes - at), unit)
                build_tiles(tiles, units, ahead, push, pop, tiles_per_iteration)
    for nest in (producer, consumer):
        if nest is not None:
            nest.op.erase()


def _row_of(source):
    """The row a tile's source starts at: a row, or (a row, the lane) of a shuffle's."""
    return source[0] if isinstance(source, tuple) else source


def _lane_of(source):
    return source[1:] if isinstance(source, tuple) else ()


def _get_tiles(move, passes, producer, consumer, units):
    """(The tiles of `passes` in the order they run beside the nests fused, (source, destination) each; the numbers of
    tiles an iteration of their loop may have, None for `units`)."""
    src, dst = move.operands[0], move.operands[1]
    rows, wide = passes[0][4:]
    tiles, tiles_per_iteration = [(p[0], p[2], *([p[1]] if isinstance(p[1], tuple) else [])) for p in passes], None
    if consumer is not None:
        source_of = {d + bank_offset(dst): s for s, d, *_ in tiles}
        taken, whole = consumer.tiles(wide)
        tiles = [(source_of[row], at) for row, at in taken]
        whole = math.lcm(whole, units)
        tiles_per_iteration = range(whole, len(tiles) // 2 + 1, whole)
    if producer is not None:
        tiles = [((*producer.counters(_row_of(s) + bank_offset(src), rows), *_lane_of(s)), d, *step)
                 for s, d, *step in tiles]
    if tiles_per_iteration is None and isinstance(tiles[0][0], tuple):
        tiles_per_iteration = range(units, len(tiles) // 2 + 1, units)
    return tiles, tiles_per_iteration


def _pushes_rows_in_turn(s_steps):
    """Whether pushes that step by `s_steps` all step alike and take each lane's own rows one behind the other, as the
    nest that stores them does: only then can that nest be fused in (_find_nests_to_fuse)."""
    step = s_steps[0]
    return len(set(s_steps)) == 1 and (step[:2] == (1, 0) if isinstance(step, tuple) else step == 1)


def _find_nests_to_fuse(move, passes, lanes, units, ahead):
    """(Producer of `move`'s source, Consumer of its destination) to fuse, or None each: the passes have one shape, a
    tile pushes whole stores of the one and pops whole loads of the other in the order they run, can_fuse allows the
    move, and tiles that make a loop alone still make one."""
    if len({(p[1], *p[3:]) for p in passes}) != 1:
        return None, None
    _, s_step, _, d_step, rows, wide = passes[0]
    producer, consumer = find_producer(move), find_consumer(move)
    if producer is not None and (not _pushes_rows_in_turn([p[1] for p in passes]) or any(
            producer.counters(_row_of(p[0]) + bank_offset(move.operands[0]), rows) is None for p in passes)):
        producer = None
    if consumer is not None:
        dst = move.operands[1]
        whole = not isinstance(s_step, tuple) or s_step[3] is None or len(move.operands) > 2
        whole = whole and d_step == 1 and wide * len(passes) == get_rows_per_lane(dst, lanes)
        taken = consumer.tiles(wide) if whole else None
        if taken is None or sorted(row for row, _ in taken[0]) != sorted(p[2] + bank_offset(dst) for p in passes):
            consumer = None

    def has_loop(before, after):
        tiles, tiles_per_iteration = _get_tiles(move, passes, before, after, units)
        return loop_period(tiles, units, ahead, tiles_per_iteration) is not None
    return can_fuse(move, producer, consumer, has_loop if has_loop(None, None) else None)


class Producer:
    """The nest `op` that alone writes a buffer, by one store of `width` rows a trip: `trips` maps each first row it
    stores to the values of the counters of the loops around the store; a loop beside the store makes a value of it."""

    def __init__(self, op, store):
        self.op, self.store, self.path, self.ivs = op, store, [], []
        block = store.block
        while True:
            loop = op_of(block.owner)
            self.path = [o for o in _ops(block) if len(o.results)] + self.path
            self.ivs.insert(0, block.arguments[0])
            if loop == op:
                break
            block = loop.block
        depends = {iv: {k} for k, iv in enumerate(self.ivs)}
        for o in self.path:
            on = set().union(*(depends.get(v, ()) for x in [o, *walk(o)] for v in x.operands))
            depends.update((r, on) for r in o.results)
        self.depends = [depends[o.results[0]] for o in self.path]
        self.width = ir.VectorType(store.operands[0].type).shape[0]
        self.trips = {row: tuple(env[iv] for iv in self.ivs) for _, row, env in _accesses_run([op], {}, {store})}

    def counters(self, first, rows):
        """The counters of the trips that store the `rows` rows from `first`, one trip's after another's; None where
        they are no whole stores."""
        trips = [self.trips.get(first + k) for k in range(0, rows, self.width)]
        return None if rows % self.width or None in trips else tuple(v for at in trips for v in at)

    def forward_store(self, counters):
        """The value each trip of `counters` stores, computed here; what depends on no counter that changed is
        the last trip's."""
        n, held, last = len(self.ivs), {}, None
        for k in range(0, len(counters), n):
            at = counters[k:k + n]
            changed = {i for i in range(n) if last is None or at[i] != last[i]}
            held.update((self.ivs[i], _index(at[i])) for i in changed)
            clone_ops([o for o, on in zip(self.path, self.depends) if last is None or on & changed], held,
                      ir.InsertionPoint.current)
            last = at
            yield held.get(self.store.operands[0], self.store.operands[0])


class Consumer:
    """The nest `op` that alone reads a buffer, by `loads`: `groups` has, for each trip of its outer loops that carry
    nothing, their counters and the first row of each load in the order they run; every load reads `width` rows. What
    stands before the inner loop of loops of one trip, `before`, runs once, ahead of the groups."""

    def __init__(self, op, loads):
        self.op, self.loads, self.ivs = op, loads, []
        self.width = ir.VectorType(loads[0].results[0].type).shape[0]
        body, outer, self.before, self.held = [op], [], [], {}
        while body and body[-1].name == FOR and len(body[-1].results) == 0 and (
                len(body) == 1 or self._runs_once(body[:-1], outer)):
            block = body[-1].regions[0].blocks[0]
            self.before += body[:-1]
            outer.append(body[-1])
            self.ivs.append(block.arguments[0])
            body = _ops(block)
        self.body, self.groups = body, []
        self._collect(outer, {})

    def _runs_once(self, ops, outer):
        """Whether `ops`, in the loops `outer`, run once and only make values, of what no pop gives."""
        return all(trip_count(o) == 1 for o in outer) and all(
            len(o.results) and not len(o.regions) and o not in self.loads and effects_list(o) is not None
            and all(mode == "read" for mode, _, _ in effects_list(o)) for o in ops)

    def start(self):
        """`before`, built here."""
        self.held = {iv: _index(v) for iv, v in zip(self.ivs, self.groups[0][0])}
        clone_ops(self.before, self.held, ir.InsertionPoint.current)

    def _collect(self, outer, env):
        if not outer:
            rows = [row for _, row, _ in _accesses_run(self.before + self.body, dict(env), set(self.loads))]
            self.groups.append((tuple(env[iv] for iv in self.ivs), rows))
            return
        for i in range(*loop_bounds(outer[0])):
            self._collect(outer[1:], {**env, outer[0].regions[0].blocks[0].arguments[0]: i})

    def tiles(self, rows):
        """([(the first row, the counters of the groups that begin in it) of each `rows` rows, in the order they are
        read], the tiles a group spans or 1); None where the loads do not read them a tile after another, or a group
        neither fills whole tiles nor divides one."""
        n, per_group = rows // self.width, len(self.groups[0][1])
        reads = [row for _, some in self.groups for row in some]
        if rows % self.width or any(len(some) != per_group for _, some in self.groups) or len(reads) % n \
                or per_group % n and n % per_group or any(
                    row != reads[k - k % n] + k % n * self.width for k, row in enumerate(reads)):
            return None
        return [(reads[k], tuple(v for at, _ in self.groups[-(-k // per_group):-(-(k + n) // per_group)] for v in at))
                for k in range(0, len(reads), n)], max(1, per_group // n)

    def forward_pop(self, counters, n, pop):
        """The next `n` loads taken from pop(), the ops up to the load after them built here; `counters` are those of
        the groups that begin with them."""
        k = len(self.ivs)
        if counters:
            self.running = self._run([counters[i:i + k] for i in range(0, len(counters), k)])
            next(self.running)
        for _ in range(n):
            try:
                self.running.send(pop())
            except StopIteration:
                pass

    def _run(self, groups):
        for at in groups:
            yield from _build(self.body, {**self.held, **{iv: _index(v) for iv, v in zip(self.ivs, at)}}, self.loads)


def _build(ops, held, loads):
    """`ops` built here with every loop among them unrolled, `held` the values that stand for theirs: a generator that
    takes by send() the value of each of `loads` it comes to."""
    for o in ops:
        if o in loads:
            held[o.results[0]] = yield
        elif o.name == FOR:
            block = o.regions[0].blocks[0]
            iv, *carried = block.arguments
            values = [held.get(v, v) for v in list(o.operands)[len(o.operands) - len(carried):]]
            for i in range(*loop_bounds(o)):
                held.update(zip(carried, values))
                held[iv] = const_index(i)
                yield from _build(_ops(block), held, loads)
                values = [held.get(v, v) for v in block.operations[len(block.operations) - 1].operands]
            held.update(zip(o.results, values))
        else:
            clone_ops([o], held, ir.InsertionPoint.current)


def _ops(block):
    return [o.operation for o in block.operations][:-1]


def _index(v):
    return const_index(v) if isinstance(v, int) else v


def _accesses_run(ops, env, accesses):
    """(access, its first row in a lane's bank or None, the counters' values) of each run of an op of `accesses`, in
    order; None where the row is not known or the rows after it are not the next ones."""
    for o in ops:
        if o.name == FOR:
            block = o.regions[0].blocks[0]
            for i in range(*loop_bounds(o)):
                env[block.arguments[0]] = i
                yield from _accesses_run(_ops(block), env, accesses)
        elif o.name == APPLY:
            env[o.results[0]] = _apply(o, o.operands, env)[0]
        elif o in accesses:
            k = 0 if o.name == LOAD else 1
            strides, base = bank_layout(o.operands[k])
            at = _apply(o, list(o.operands)[k + 1:], env)
            width = ir.VectorType((o.results[0] if o.name == LOAD else o.operands[0]).type).shape[0]
            yield o, None if None in at or width > 1 and strides[-1] != 1 else base + sum(a * s for a, s in zip(at, strides)), dict(env)


def _apply(op, operands, env):
    """The results of the affine map of `op` at `operands`, None for each when an operand is not known."""
    amap = ir.AffineMapAttr(op.attributes["map"]).value
    at = [env[v] if v in env else const_int(v) for v in operands]
    if None in at:
        return [None] * len(amap.results)
    return [eval_affine(e, at[:amap.n_dims], at[amap.n_dims:]) for e in amap.results]


def _users_of(root):
    """The ops that take the buffer `root` or a view of it, the views and what only frees it aside."""
    out, work = [], [root]
    while work:
        v = work.pop()
        for u in v.uses:
            o = op_of(u.owner)
            views = [r for r in o.results if is_memref(r) and view_root(r) == root]
            work += views
            if not views and o not in out:
                out.append(o)
    return out


def _erase_unused(root):
    """The buffer `root`, its views and its frees erased, when nothing else takes it."""
    if name_of(producer(root)) != "memref.alloc" or _users_of(root):
        return

    def erase(v):
        for o in {op_of(u.owner) for u in v.uses}:
            for r in o.results:
                erase(r)
            o.erase()
    erase(root)
    producer(root).erase()


def can_fuse(move, before, after, has_loop=None):
    """(`before`, `after`), the Producer and the Consumer beside `move` or None, less those that may not run a tile at a
    time where the fused loop will stand, at the consumer, else at `move`, or whose tiles `has_loop` refuses."""
    options = ((before, after), (before, None), (None, after))
    return next((o for o in options if _may_fuse(move, *o) and (has_loop is None or has_loop(*o))), (None, None))


def _may_fuse(move, before, after):
    """Whether the ops fused may move to where the last of them stands: none they pass writes what they read or touches
    what they write, and the last writes nothing the first reads."""
    moved = ([] if before is None else [before.op]) + ([] if after is None else [move])
    if not moved:
        return False
    last = move if after is None else after.op
    ops = [op_of(o) for o in move.block.operations]
    passed = [o for o in ops[ops.index(moved[0]):ops.index(last)] if o not in moved]
    ours, theirs, (at_last,) = ([_effects(o) for o in some] for some in (moved, passed, [last]))
    if None in (*ours, *theirs, at_last):
        return False
    reads, writes = (set().union(*(e[k] for e in ours)) for k in (0, 1))
    return not any(w & (reads | writes) or r & writes for r, w in theirs) and not ours[0][0] & at_last[1]


def find_producer(move):
    """The Producer of `move`'s source, a nest before it in its block with one store, whose loops have constant bounds
    and each hold the store or make a value of it, or None."""
    root = view_root(move.operands[0])
    stores = [o for o in _users_of(root) if o != move]
    if name_of(producer(root)) != "memref.alloc" or len(stores) != 1 or stores[0].name != STORE \
            or view_root(stores[0].operands[1]) != root:
        return None
    nest = _nest_around(stores[0], move.block)
    if nest is None or not nest.is_before_in_block(move):
        return None
    around = [o for o in _loops(nest) if stores[0] in walk(o)]
    if any((len(o.results) > 0) == (o in around) for o in _loops(nest)):
        return None
    effects = _effects(nest)
    if any(not o.results or o.regions for o in walk(nest) if o.name not in (FOR, STORE, "affine.yield")) \
            or effects is None or effects[1] != {_key(root)} or _key(root) in effects[0]:
        return None
    made = Producer(nest, stores[0])
    trips = math.prod(trip_count(o) for o in around)
    return made if None not in made.trips and len(made.trips) == trips else None


def find_consumer(move):
    """The Consumer of `move`'s destination, a nest after it in its block that reads it by loads of one type and whose
    loops have constant bounds, or None."""
    root = view_root(move.operands[1])
    loads = [o for o in _users_of(root) if o != move]
    if name_of(producer(root)) != "memref.alloc" or not loads or any(o.name != LOAD for o in loads):
        return None
    nest = _nest_around(loads[0], move.block)
    if nest is None or not move.is_before_in_block(nest) or len(nest.results) or _effects(nest) is None \
            or any(around is None or around != nest for around in (_nest_around(o, move.block) for o in loads)) \
            or any(o.results[0].type != loads[0].results[0].type for o in loads):
        return None
    made = Consumer(nest, loads)
    return made if all(rows and None not in rows for _, rows in made.groups) else None


def _nest_around(op, block):
    """The op of `block` around `op` when it is an affine.for and every loop in it has constant bounds; else None."""
    while op is not None and op.block != block:
        op = None if op.name == "func.func" else op_of(op.parent)
    if op is None or op.name != FOR or any(not trip_count(o) for o in _loops(op)):
        return None
    return op


def _loops(nest):
    return [nest] + walk(nest, FOR)


def _key(v):
    """What tells the buffer `v` names from every other: a global's symbol or an alloc's value; "" for the rest,
    which may name each other's memory."""
    root = view_root(v)
    return slot_of(root) or (root if name_of(producer(root)) == "memref.alloc" else "")


def _effects(op):
    """(the buffers read, the buffers written) under `op`, by the effects its ops state; a unit op, which states none,
    writes the buffers it takes. None where another op states none."""
    from .to_vcix import TO_VCIX
    reads, writes = set(), set()
    for o in [op, *walk(op)]:
        if o.name in (FOR, "affine.yield"):
            continue
        if o.name == "pytorchsim.convert_layout":
            reads.add(_key(o.operands[0]))
            writes.add(_key(o.operands[1]))
            continue
        stated = effects_list(o)
        if stated is None:
            if o.name not in TO_VCIX:
                return None
            stated = [("write", "", v) for v in o.operands if is_memref(v)]
        for mode, resource, v in stated:
            if v is not None and is_memref(v):
                (reads if mode == "read" else writes).add(_key(v))
            elif resource == "":
                return None
    return reads, writes
