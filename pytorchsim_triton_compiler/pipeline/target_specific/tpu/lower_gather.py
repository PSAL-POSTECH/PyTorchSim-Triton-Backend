"""lower_gather: every `pytorchsim.gather` along the lanes onto the cross-lane unit (tpu::Xlu) -- the
index rows set as its pattern, each source row pushed through ARBITRARY and popped into the
destination; a gather inside each lane's bank is the shared vrgather lowering (gather_in_bank), and one of
windows moves registers inside each lane (_lower_window_gather). One of single elements from a tile of another length
goes an index at a time (_lower_element_gather). And every `pytorchsim.scatter` as the v6e runs one: the
rows of a matrix one by one (_lower_scatter_in_order), other windows by _lower_window_scatter, single elements of 64 bits,
a pair of arrays there, by _lower_scatter, and narrower ones by _lower_array_scatter."""

import math

from ....dialect.pytorchsim import (
    GatherOp, ScatterOp, StridedLoadOp, gathers_elements, gathers_windows, reads_scalar_index)
from ...target_independent.mark_runtime_attributes import TILE_CONTROL
from .pytorchsim_tpu import XluPushOp, XluSetPatternOp
from ....support.bank_layout import bank_and_base, bank_view, build_a_scratchpad_alloc, get_rows_per_lane
from .gather_in_bank import known_row, lower_gather_in_bank
from .lower_step import build_step
from ....support.ir_utils import (
    attr_int, build_serial_loop, build_trip_loop, const_index, elem_bits, funcs, transfer_read, transfer_write, walk,
    walk_ops, zero_of)
from ....support.vcix import bitcast, i64 as a64, word_vector
from .units import lane_number
from .xlu import (
    OUTPUT_KEY, QUEUE_KEY, batches, build_pop, crossing_words, crossings_of, element_from_words, output_entries,
    refuse, register_bits)

import mlir.ir as ir  # noqa: E402
from ....support.passes import pass_name  # noqa: E402

NAME = pass_name(__name__)
SCATTER_UNROLL = 16
GATHER_UNROLL = 64
ARRAY_UNROLL = 256

FORBIDS = (GatherOp.OPERATION_NAME, ScatterOp.OPERATION_NAME)

MARKERS = FORBIDS


def run(module, *, subtarget, **_):
    """Every gather lowered where it stands: along the lanes a push or a pop a register at most, in a lane's bank on the
    register group that holds the row an index reaches over."""
    queue = int(subtarget.cp[QUEUE_KEY]) if QUEUE_KEY in subtarget.cp else None
    groups = _gather_groups(module)
    cap = output_entries(subtarget) if groups else None
    known = [known_row(group[0].operands[1], subtarget.vector_lanes) for group in groups]
    for group, row in zip(groups, known):
        _lower_gather(group, subtarget.vector_lanes, subtarget.vlen_bits, cap, queue, row)
    for func in funcs(module):
        for op in [o for o in walk(func.operation) if gathers_windows(o)]:
            _lower_window_gather(op, subtarget.vector_lanes, subtarget.vlen_bits)
        for op in [o for o in walk(func.operation) if gathers_elements(o)]:
            _lower_element_gather(func, op, subtarget.vector_lanes, subtarget.vlen_bits, output_entries(subtarget))
        for op in walk(func.operation, ScatterOp.OPERATION_NAME):
            if _is_in_order(op, subtarget):
                _lower_scatter_in_order(op, subtarget.vector_lanes, subtarget.vlen_bits)
            elif ir.MemRefType(op.operands[0].type).rank > 1:
                _lower_window_scatter(func, op, subtarget.vector_lanes, subtarget.vlen_bits)
            elif elem_bits(ir.MemRefType(op.operands[0].type).element_type) <= 32:
                _lower_array_scatter(func, op, subtarget.vector_lanes, subtarget.vlen_bits, output_entries(subtarget))
            else:
                _lower_scatter(func, op, subtarget.vector_lanes, subtarget.vlen_bits, output_entries(subtarget))
    return module


def _gathers_in(module):
    return [o.operation for region in module.operation.regions for b in region.blocks
            for o in walk_ops(b) if o.operation.name == "pytorchsim.gather"
            and not gathers_windows(o) and not gathers_elements(o)]


def _gather_groups(module):
    """The gathers, those along the lanes that follow one another reading one index buffer, none
    writing what another reads, as one group: one pattern serves them all, as the v6e's one
    vset.pattern serves each vperm after it."""
    groups = []
    for op in _gathers_in(module):
        last = groups[-1][-1] if groups else None
        if (last is not None and ir.IntegerAttr(op.attributes["axis"]).value == 0
                and ir.IntegerAttr(last.attributes["axis"]).value == 0
                and op.operands[1] == last.operands[1] and _follows(op, last)
                and all(op.operands[0] != g.operands[2] and op.operands[2] not in (g.operands[0], g.operands[1])
                        for g in groups[-1])):
            groups[-1].append(op)
        else:
            groups.append([op])
    return groups


def _follows(op, before):
    """Whether `op` comes right after `before` in one block, nothing between them."""
    if before.parent != op.parent:
        return False
    prev = None
    for o in _block_ops(op):
        if o == op:
            return prev == before
        prev = o
    return False


def _block_ops(op):
    """The ops of the block that holds `op`, in order."""
    for region in op.parent.regions:
        for b in region.blocks:
            ops = [o.operation for o in b.operations]
            if any(o == op for o in ops):
                return ops
    return []


def _consumer_rows(group, rows_per_lane):
    """The loop right after `group` that reads a destination and walks the banks a register group of
    rows a trip, in order from the first, touching each destination only at its own rows: (that loop,
    the loads of each destination, whether the loop stores each one, the rows a trip), or None."""
    from ....support.ir_utils import loop_bounds, trip_count, walk
    ops = _block_ops(group[-1])
    at = [k for k, o in enumerate(ops) if o == group[-1].operation]
    loop, outer = (ops[at[0] + 1] if at and at[0] + 1 < len(ops) else None), []
    while loop is not None and loop.name == "affine.for":
        body = list(loop.regions[0].blocks[0].operations)[:-1]
        if len(body) != 1 or body[0].name != "affine.for":
            break
        outer.append(loop)
        loop = body[0].operation
    if loop is None or loop.name != "affine.for":
        return None
    if any(trip_count(o) != 1 or loop_bounds(o)[0] != 0 for o in outer):
        return None
    first, end, step = loop_bounds(loop)
    if first != 0 or end != rows_per_lane or not step or rows_per_lane % step:
        return None
    ivs = [o.regions[0].blocks[0].arguments[0] for o in outer + [loop]]
    body = loop.regions[0].blocks[0]
    dsts = [g.operands[2] for g in group]
    loads, stored = {k: [] for k in range(len(dsts))}, set()
    for o in walk(loop):
        for k, d in enumerate(dsts):
            if not any(v == d for v in o.operands):
                continue
            mem = {"affine.vector_load": 0, "affine.vector_store": 1}.get(o.name)
            if mem is None or o.operands[mem] != d or o.parent.operation != loop:
                return None
            m = ir.AffineMapAttr(o.attributes["map"]).value
            vec = ir.VectorType(o.results[0].type if mem == 0 else o.operands[0].type)
            if (m != ir.AffineMap.get_identity(len(ivs)) or vec.shape != [step]
                    or list(o.operands)[mem + 1:] != ivs):
                return None
            (loads[k].append(o) if mem == 0 else stored.add(k))
    if not any(loads.values()):
        return None
    return loop, loads, stored, step, ivs


def _lower_gather(group, lanes, vlen, cap, queue=None, known=None):
    """Gathers on buffers that share one index (_gather_groups). Along the lane axis (axis 0 of the
    banks): each register of rows, the index rows set once as the pattern (xlu_set_pattern),
    every gather's source rows pushed with the shuffle before ARBITRARY, every push before the first
    pop, each pop into its destination's rows -- lane l of row r takes lane index[l, r] of source row
    r, as the v6e's vset.pattern + a vperm per register. When the next loop reads the destinations a
    register group of rows a trip (_consumer_rows), the pushes go a trip's rows at a time before it
    and each trip pops its own rows, as the v6e pops a vperm where its value is used. Each push is a tile
    of its own, its result a slot an element pushed: when the pushes do not all fit `cap` (the
    output queue's slots, OUTPUT_KEY), they go in batches of at most `cap` elements, each popped
    before the next is pushed, and no consumer pops them. An axis longer than the lanes is refused: an
    index along it may name an element of another row. `known`: the index's known_row."""
    from mlir.dialects import arith
    from ....contract.machine import ISA_MAX_LMUL
    op = group[0]
    index = op.operands[1]
    axis = ir.IntegerAttr(op.attributes["axis"]).value
    if axis != 0:
        return lower_gather_in_bank(op, lanes, vlen, ISA_MAX_LMUL, known)
    for g in group:
        bits = elem_bits(ir.MemRefType(g.operands[0].type).element_type)
        if not crossings_of(bits)[0]:
            return refuse("gather", g, crossings_of(bits)[1])
        if ir.MemRefType(g.operands[0].type).shape[0] > lanes:
            return refuse("gather", g, f"its axis is longer than the {lanes} lanes, so an index may "
                                    "name another register's element")
    rows_per_lane = get_rows_per_lane(index, lanes)
    if rows_per_lane is None or any(get_rows_per_lane(v, lanes) != rows_per_lane for g in group for v in (g.operands[0], g.operands[2])):
        return refuse("gather", op, "its sources, index and destinations are not one bank shape")
    i64, i32 = ir.IntegerType.get_signless(64), ir.IntegerType.get_signless(32)
    ielt = ir.MemRefType(index.type).element_type
    w = min([rows_per_lane, vlen // max(32, elem_bits(ielt))] + [
        vlen // register_bits(ir.MemRefType(g.operands[0].type).element_type) for g in group])
    # The elements a row of every member pushes: a push of each word of the element.
    per_row = sum(crossings_of(elem_bits(ir.MemRefType(g.operands[0].type).element_type))[0] for g in group)
    consumer = _consumer_rows(group, rows_per_lane) if queue is not None and rows_per_lane * per_row <= cap else None
    if consumer is not None:
        w = consumer[3]
    w = min(w, cap // per_row)
    if w < 1:
        return refuse("gather", op, f"a row of its {len(group)} gathers pushes {per_row} elements, more "
                                    f"than the {cap} slots of the output queue ({OUTPUT_KEY})")
    groups = [(at, min(w, rows_per_lane - at)) for at in range(0, rows_per_lane, w)]
    with ir.InsertionPoint(op):
        idx_bank = bank_view(index, lanes)
        members = [(bank_view(g.operands[0], lanes), bank_view(g.operands[2], lanes),
                    ir.MemRefType(g.operands[0].type).element_type) for g in group]
        const = lambda t, v: arith.ConstantOp(t, v).result

        def push(at, n):
            ity = ir.VectorType.get([n], ielt)
            lanes_of = transfer_read(ity, idx_bank, [const_index(0), const_index(at)], zero_of(ielt), True)
            if ielt != i32:
                lanes_of = (arith.TruncIOp if elem_bits(ielt) > 32 else arith.ExtSIOp)(
                    ir.VectorType.get([n], i32), lanes_of).result
            rvl = const(i64, a64(n))
            XluSetPatternOp(lanes_of, rvl)
            for src_bank, _dst_bank, elt in members:
                bits, wide = elem_bits(elt), ir.VectorType.get([n], elt)
                v = transfer_read(wide, src_bank, [const_index(0), const_index(at)], zero_of(elt), True)
                for h in range(crossings_of(bits)[0]):
                    XluPushOp(crossing_words(bitcast(v, word_vector(wide)) if v.type != word_vector(wide)
                                             else v, bits)[h], rvl, "permute", last=True)

        def pop(at, n):
            for _src_bank, dst_bank, elt in members:
                bits, wide = elem_bits(elt), ir.VectorType.get([n], elt)
                wide_w = word_vector(wide)
                for h in range(crossings_of(bits)[0]):
                    got = build_pop(n, bits, vlen, "permute")
                    there = None
                    if h:
                        there = transfer_read(wide, dst_bank, [const_index(0), const_index(at)], zero_of(elt), True)
                        there = bitcast(there, wide_w) if there.type != wide_w else there
                    got = element_from_words(got, h, bits, wide_w, there)
                    transfer_write(bitcast(got, wide) if got.type != wide else got, dst_bank,
                                   [const_index(0), const_index(at)], True)
        if queue is None:
            for at, n in groups:
                push(at, n)
                pop(at, n)
        elif consumer is not None:
            for at, n in groups:
                push(at, n)
        else:
            for batch in batches([n * per_row for _, n in groups], cap):
                for k in batch:
                    push(*groups[k])
                for k in batch:
                    pop(*groups[k])
    if consumer is not None:
        _pop_in_consumer(group, consumer, vlen)
    for g in group:
        g.erase()
    return True


def _pop_in_consumer(group, consumer, vlen):
    """Each trip of the consumer loop pops its rows of every destination, in the order they were
    pushed, and reads them from the pop; they reach the destination too unless the loop stores
    its own over them."""
    from mlir.dialects import affine
    loop, loads, stored, n, ivs = consumer
    body = loop.regions[0].blocks[0]
    popped = []
    with ir.InsertionPoint(list(body.operations)[0]), loop.location:
        for g in group:
            elt = ir.MemRefType(g.operands[0].type).element_type
            bits, wide = elem_bits(elt), ir.VectorType.get([n], elt)
            wide_w = word_vector(wide)
            got = None
            for h in range(crossings_of(bits)[0]):
                word = build_pop(n, bits, vlen, "permute")
                got = element_from_words(word, h, bits, wide_w, got)
            popped.append(bitcast(got, wide) if got.type != wide else got)
        for k, (g, got) in enumerate(zip(group, popped)):
            if k not in stored:
                affine.AffineVectorStoreOp(got, g.operands[2], ivs, ir.AffineMap.get_identity(len(ivs)))
    for k, got in enumerate(popped):
        for o in loads[k]:
            o.results[0].replace_all_uses_with(got)
            o.erase()


def _get_named(op):
    """How many elements of the scatter `op` may name a place: the rest of its tile is padding."""
    size = ir.MemRefType(op.operands[0].type).shape[0]
    return max(attr_int(op, "count"), 1) if "count" in op.attributes else size


def _count_rows(first, chunk, rows):
    """The rows of `rows` in the chunk that starts at row `first`: a number where every chunk has as many."""
    from mlir.dialects import arith
    if rows <= chunk or rows % chunk == 0:
        return min(rows, chunk)
    return arith.MinSIOp(arith.SubIOp(const_index(rows), first).result, const_index(chunk)).result


def _lower_array_scatter(func, op, lanes, vlen, cap):
    """A scatter of elements one array holds (at most 32 bits), in order, as XLA's SortedScatterEmitter runs one that is
    not sorted: indices and values are read as scalars, and the lane an index names stores the value in the row it
    names, ARRAY_UNROLL elements a trip. Nothing is read back, so the last of equal indices stays."""
    from mlir.dialects import arith, memref, vector
    src, index, init = op.operands
    elt, i32, i64 = ir.MemRefType(src.type).element_type, *(ir.IntegerType.get_signless(b) for b in (32, 64))
    narrow, one = ir.IntegerType.get_signless(elem_bits(elt)), ir.VectorType.get([1], elt)
    count, depth = (get_rows_per_lane(v, lanes) for v in (src, init))
    named = _get_named(op)
    used, named_rows = min(lanes, named), -(-named // lanes)
    chunk = min(vlen // 32, count)
    rows = min(max(ARRAY_UNROLL // lanes, 1), chunk)
    cst = lambda v: arith.ConstantOp(i32, v).result
    with ir.InsertionPoint(op), op.location:
        init_bank, zero = bank_view(init, lanes), const_index(0)
        own = arith.TruncIOp(ir.VectorType.get([1], i32),
                             lane_number(arith.ConstantOp(i64, a64(1)).result, 1)).result
        numbers, values = (build_a_scratchpad_alloc(func, [1, lanes * chunk], i32) for _ in range(2))
        turn, at_chunk = build_serial_loop(ir.InsertionPoint(op), -(-named_rows // chunk))
    with at_chunk, op.location:
        first = arith.MulIOp(turn, const_index(chunk)).result
        for scalars, source in ((numbers, index), (values, src)):
            _build_scalars(source, scalars, first, chunk, used, lanes, vlen, cap)
        left = _count_rows(first, chunk, named_rows)
        trips = -(-left // rows) if isinstance(left, int) else arith.CeilDivSIOp(left, const_index(rows)).result
        trip, at_trip = build_serial_loop(ir.InsertionPoint.current, trips)
    with at_trip, op.location:
        start = arith.MulIOp(trip, const_index(rows)).result
        for r in range(rows):
            for lane in range(used):
                at = [zero, arith.AddIOp(start, const_index(lane * chunk + r)).result]
                place, value = (memref.LoadOp(scalars, at).result for scalars in (numbers, values))
                inside = arith.CmpIOp(arith.CmpIPredicate.ult, place, cst(depth * lanes)).result
                lane_of = arith.SelectOp(inside, arith.AndIOp(place, cst(lanes - 1)).result, cst(-1)).result
                row = arith.AndIOp(arith.ShRUIOp(place, cst(lanes.bit_length() - 1)).result, cst(depth - 1)).result
                mine = arith.CmpIOp(arith.CmpIPredicate.eq, own, vector.BroadcastOp(own.type, lane_of).result).result
                value = value if narrow == i32 else arith.TruncIOp(narrow, value).result
                wide = vector.BroadcastOp(ir.VectorType.get([1], narrow), value).result
                transfer_write(wide if elt == narrow else bitcast(wide, one), init_bank,
                               [zero, arith.IndexCastOp(ir.IndexType.get(), row).result], True, mine)
    op.erase()


def _pushed_ahead(used, room):
    """The elements of `used` lanes pushed ahead of the pops, where `room` fit the output slots: SCATTER_UNROLL at most,
    and where that is not all of them a power of two, which divides the lanes, so no trip walks past the last one."""
    ahead = min(SCATTER_UNROLL, used, room)
    return ahead if ahead == used else 1 << ahead.bit_length() - 1


def _lower_scatter(func, op, lanes, vlen, cap):
    """A scatter an element at a time, in order, as the v6e's XLA emits it: a value crosses to every lane, the register
    of rows its index falls in is loaded, the lane and row it names takes the value, and the register is stored
    (_build_private_scatter). The loop is unrolled by SCATTER_UNROLL, as XLA's is, whose crossings are pushed first, each
    a tile of its own: its pop takes all of it. It ends with the rows of the last element that names a place."""
    from mlir.dialects import arith, memref, vector
    src, index, init = op.operands
    elt = ir.MemRefType(src.type).element_type
    bits, i32, i64 = elem_bits(elt), ir.IntegerType.get_signless(32), ir.IntegerType.get_signless(64)
    words, why = crossings_of(bits)
    if not words:
        return refuse("scatter", op, why)
    count, depth = (get_rows_per_lane(v, lanes) for v in (src, init))
    named = _get_named(op)
    used, named_rows = min(lanes, named), -(-named // lanes)
    rows = min(vlen // 32, depth)
    ahead = _pushed_ahead(used, cap // (rows * words))
    trips = -(-used // ahead)
    vec, ivec = ir.VectorType.get([rows], elt), ir.VectorType.get([rows], i32)
    splat = lambda t, v: vector.BroadcastOp(t, v).result
    cst = lambda v: arith.ConstantOp(i32, v).result
    with ir.InsertionPoint(op), op.location:
        src_bank, init_bank, zero = bank_view(src, lanes), bank_view(init, lanes), const_index(0)
        rvl = arith.ConstantOp(i64, a64(rows)).result
        steps = arith.MulIOp(build_step(rows, i32, vlen), splat(ivec, cst(lanes))).result
        own = arith.AddIOp(steps, arith.TruncIOp(ivec, lane_number(rvl, rows)).result).result
        chunk = min(vlen // 32, count)
        numbers = build_a_scratchpad_alloc(func, [1, trips * ahead * chunk], i32)
        copies = bank_view(build_a_scratchpad_alloc(func, [1, ahead * rows], elt), lanes)
        table, flags = (build_a_scratchpad_alloc(func, [1, ahead + 1], i32) for _ in range(2))
        turn, at_chunk = build_serial_loop(ir.InsertionPoint(op), -(-named_rows // chunk))
    with at_chunk, op.location:
        first = arith.MulIOp(turn, const_index(chunk)).result
        _build_scalars(index, numbers, first, chunk, trips * ahead, lanes, vlen, cap)
        k, at_row = build_serial_loop(ir.InsertionPoint.current, _count_rows(first, chunk, named_rows))
    with at_row, op.location:
        one = ir.VectorType.get([1], elt)
        mine = transfer_read(one, src_bank, [zero, arith.AddIOp(first, k).result], zero_of(elt), True)
        wide = splat(vec, mine)
        crossing = crossing_words(bitcast(wide, word_vector(vec)) if vec != word_vector(vec) else wide, bits)
        block, at_block = build_serial_loop(ir.InsertionPoint.current, trips)
    with at_block, op.location:
        base = arith.MulIOp(block, const_index(ahead)).result
        for i in range(ahead):
            _set_source_lane(arith.AddIOp(base, const_index(i)).result)
            for word in crossing:
                XluPushOp(word, rvl, "permute", last=True)

        def pop():
            got = None
            for h in range(words):
                got = element_from_words(build_pop(rows, bits, vlen, "permute"), h, bits, word_vector(vec), got)
            return bitcast(got, vec) if got.type != vec else got
        first = arith.AddIOp(arith.MulIOp(base, const_index(chunk)).result, k).result

        def place(i):
            return memref.LoadOp(numbers, [zero, arith.AddIOp(first, const_index(i * chunk)).result]).result
        _build_private_scatter(place, ahead, pop, own, init_bank, copies, table, flags, vec, lanes, depth, vlen)
    op.erase()


def _lower_window_gather(op, lanes, vlen):
    """A gather of windows spread over the lanes, SCATTER_UNROLL a trip and those left behind the loop: each lane's rows
    of a window copied from where the index says, in runs of one step where the source is a view of a slot. No element
    leaves its lane."""
    from mlir.dialects import arith, memref
    src, index, init = op.operands
    elt, count = ir.MemRefType(src.type).element_type, ir.MemRefType(index.type).shape[-1]
    rows, n = get_rows_per_lane(init, lanes) // count, min(SCATTER_UNROLL, count)
    window_step, step, runs = _get_window_runs(op)
    run = rows // len(runs)
    part = min(run, vlen // elem_bits(elt))
    at = lambda w, step, r: arith.AddIOp(arith.MulIOp(w, const_index(step)).result, r).result

    def copy(first, n):
        for i in range(n):
            window = arith.AddIOp(first, const_index(i)).result
            place = memref.LoadOp(index, [zero, window]).result
            place = arith.IndexCastOp(ir.IndexType.get(), place).result
            place = at(place, window_step, zero if base is None else base)
            for k, start in enumerate(runs):
                for r, size in _registers(run, part):
                    vec = ir.VectorType.get([size], elt)
                    row = [zero, arith.AddIOp(place, const_index(start + r * step)).result]
                    got = transfer_read(vec, src, row, zero_of(elt), True) if step == 1 \
                        else StridedLoadOp(vec, src, row, step, size).result
                    transfer_write(got, init, [zero, at(window, rows, const_index(k * run + r))], True)
    with ir.InsertionPoint(op), op.location:
        (src, base), init, zero = bank_and_base(src, lanes), bank_view(init, lanes), const_index(0)
        turn, at_turn = build_trip_loop(ir.InsertionPoint(op), count // n)
    with at_turn, op.location:
        copy(arith.MulIOp(turn, const_index(n)).result, n)
    if count % n:
        with ir.InsertionPoint(op), op.location:
            copy(const_index(count - count % n), count % n)
    op.erase()


def _lower_element_gather(func, op, lanes, vlen, cap):
    """A gather of an element per index, in order, as the v6e's XLA emits it: for each index, a scalar read of the
    copy the prologue made or _build_scalars makes, the row it falls in is loaded, its lane's element crosses to every
    lane, and the lane of that index stores it. Unrolled by GATHER_UNROLL, as XLA's; the crossings are pushed before the
    first pop. An index is kept within the source: gem5 times the loop over indices no one wrote."""
    from mlir.dialects import arith, memref, vector
    src, index, init = op.operands
    elt = ir.MemRefType(src.type).element_type
    bits, i32, i64 = elem_bits(elt), ir.IntegerType.get_signless(32), ir.IntegerType.get_signless(64)
    words, why = crossings_of(bits)
    if not words:
        return refuse("gather", op, why)
    copied, size = reads_scalar_index(op), math.prod(ir.MemRefType(index.type).shape)
    size = min(size, math.prod(ir.MemRefType(init.type).shape))
    used, named_rows = min(lanes, size), -(-size // lanes)
    chunk = named_rows if copied else min(vlen // 32, get_rows_per_lane(index, lanes))
    ahead = min(GATHER_UNROLL, used, cap // words)
    one, cst = ir.VectorType.get([1], elt), lambda v: arith.ConstantOp(i32, v).result
    with ir.InsertionPoint(op), op.location:
        src_bank, init_bank, zero = bank_view(src, lanes), bank_view(init, lanes), const_index(0)
        rvl = arith.ConstantOp(i64, a64(1)).result
        own = arith.TruncIOp(ir.VectorType.get([1], i32), lane_number(rvl, 1)).result
        numbers = None if copied else build_a_scratchpad_alloc(func, [1, lanes * chunk], i32)
        turn, at_chunk = build_serial_loop(ir.InsertionPoint(op), -(-named_rows // chunk))
    with at_chunk, op.location:
        first = arith.MulIOp(turn, const_index(chunk)).result
        if not copied:
            _build_scalars(index, numbers, first, chunk, used, lanes, vlen, cap)
        k, at_row = build_serial_loop(ir.InsertionPoint.current, _count_rows(first, chunk, named_rows))
    with at_row, op.location:
        block, at_block = build_serial_loop(ir.InsertionPoint.current, -(-used // ahead))
    with at_block, op.location:
        base = arith.MulIOp(block, const_index(ahead)).result
        at = [arith.AddIOp(base, const_index(i)).result for i in range(ahead)]
        for lane in at:
            place = _read_copied_index(index, arith.AddIOp(arith.MulIOp(k, const_index(lanes)).result, lane).result,
                                       size) if copied else \
                memref.LoadOp(numbers, [zero, arith.AddIOp(
                    arith.MulIOp(lane, const_index(chunk)).result, k).result]).result
            place = arith.MinUIOp(place, cst(math.prod(ir.MemRefType(src.type).shape) - 1)).result
            row = arith.ShRUIOp(place, cst(lanes.bit_length() - 1)).result
            held = transfer_read(one, src_bank, [zero, arith.IndexCastOp(ir.IndexType.get(), row).result],
                                 zero_of(elt), True)
            _set_source_lane(arith.IndexCastOp(
                ir.IndexType.get(), arith.AndIOp(place, cst(lanes - 1)).result).result)
            for word in crossing_words(bitcast(held, word_vector(one)) if one != word_vector(one) else held, bits):
                XluPushOp(word, rvl, "permute", last=True)
        to = arith.AddIOp(first, k).result
        for lane in at:
            got = None
            for h in range(words):
                got = element_from_words(build_pop(1, bits, vlen, "permute"), h, bits, word_vector(one), got)
            mine = arith.CmpIOp(arith.CmpIPredicate.eq, own, vector.BroadcastOp(
                own.type, arith.IndexCastOp(i32, lane).result).result).result
            transfer_write(bitcast(got, one) if got.type != one else got, init_bank, [zero, to], True, mine)
    op.erase()


def _read_copied_index(copy, i, size):
    """Index `i` of a gather as a 32-bit integer, read in the scalar instructions' `copy`: the last one past its `size`,
    as a loop over whole rows or whole trips runs on."""
    from mlir.dialects import arith, memref
    i32 = ir.IntegerType.get_signless(32)
    got = memref.LoadOp(copy, [arith.MinUIOp(i, const_index(size - 1)).result]).result
    if got.type != i32:
        got = (arith.TruncIOp if elem_bits(got.type) > 32 else arith.ExtUIOp)(i32, got).result
    return got


def _registers(rows, part):
    """`rows` rows of a lane in registers of `part`, the last one of the rows left: (where each starts, its rows)."""
    return [(begin, min(part, rows - begin)) for begin in range(0, rows, part)]


def _get_window_runs(op):
    """Of the source of `op`, a gather of windows: how far apart in a lane two windows are, two rows of a run, and
    where each run of a window starts."""
    src, axis = ir.MemRefType(op.operands[0].type), ir.IntegerAttr(op.attributes["axis"]).value
    strides, _ = src.get_strides_and_offset()
    inner = [(strides[k], n) for k, n in enumerate(src.shape) if k not in (0, axis) and n != 1] or [(1, 1)]
    step, run = inner.pop()
    while inner and inner[-1][0] == step * run:
        run *= inner.pop()[1]
    starts = [0]
    for stride, n in inner:
        starts = [start + k * stride for start in starts for k in range(n)]
    return strides[axis], step, starts


def _is_in_order(op, subtarget):
    """Whether the v6e's XLA writes the rows of the scatter `op` one after another (its SortedScatterEmitter, which it
    takes for unsorted indices too): the rows of a matrix, which it holds whole at 4 bytes an element beside two copies
    of the updates of a step within 39/40 of its scoped scratchpad."""
    if "matrix_rows" not in op.attributes:
        return False
    lanes, (src, index, init) = subtarget.vector_lanes, op.operands
    count, up = ir.MemRefType(index.type).shape[-1], lambda n, to: -(-n // to) * to
    width = get_rows_per_lane(src, lanes) // count * lanes
    rows, step = up(get_rows_per_lane(init, lanes) * lanes // width, 8), min(512, up(count, lanes))
    return 4 * width * (rows + 2 * step) < subtarget.spad_scoped * lanes * 39 // 40


def _lower_scatter_in_order(op, lanes, vlen):
    """A scatter of the rows of a matrix, each written straight to its place in the order of the indices, so the last of
    two equal ones stays; one outside is masked off. SCATTER_UNROLL a trip, where XLA unrolls 512."""
    from mlir.dialects import arith, memref, vector
    src, index, init = op.operands
    elt, count = ir.MemRefType(src.type).element_type, ir.MemRefType(index.type).shape[-1]
    rows, depth = get_rows_per_lane(src, lanes) // count, get_rows_per_lane(init, lanes)
    n, part = min(SCATTER_UNROLL, count), min(rows, vlen // elem_bits(elt))
    i32 = ir.IntegerType.get_signless(32)
    cst = lambda v: arith.ConstantOp(i32, v).result
    with ir.InsertionPoint(op), op.location:
        src, init, zero = bank_view(src, lanes), bank_view(init, lanes), const_index(0)
        turn, at_turn = build_serial_loop(ir.InsertionPoint(op), count // n)
    with at_turn, op.location:
        first = arith.MulIOp(turn, const_index(n)).result
        for i in range(n):
            at = arith.AddIOp(first, const_index(i)).result
            place = memref.LoadOp(index, [zero, at]).result
            place = arith.TruncIOp(i32, place).result if elem_bits(place.type) > 32 else place
            inside = arith.CmpIOp(arith.CmpIPredicate.ult, place, cst(depth // rows)).result
            here = arith.MulIOp(at, const_index(rows)).result
            there = arith.IndexCastOp(ir.IndexType.get(), arith.MulIOp(place, cst(rows)).result).result
            for r, size in _registers(rows, part):
                begin, to = (arith.AddIOp(v, const_index(r)).result for v in (here, there))
                vec, mask = ir.VectorType.get([size], elt), vector.BroadcastOp(
                    ir.VectorType.get([size], inside.type), inside).result
                transfer_write(transfer_read(vec, src, [zero, begin], zero_of(elt), True), init, [zero, to], True, mask)
    op.erase()


def _lower_window_scatter(func, op, lanes, vlen):
    """A scatter of windows spread over the lanes, SCATTER_UNROLL a trip, as the v6e's XLA emits it: the windows go to a
    buffer beside, each then to a copy of its own while a later one of the same place marks the earlier replaced, and
    the copies back to their places (_build_copy_back). No element leaves its lane."""
    from mlir.dialects import arith, memref
    src, index, init = op.operands
    elt, count = ir.MemRefType(src.type).element_type, ir.MemRefType(index.type).shape[-1]
    rows, depth = get_rows_per_lane(src, lanes) // count, get_rows_per_lane(init, lanes)
    n, part = min(SCATTER_UNROLL, count), min(rows, vlen // elem_bits(elt))
    i32 = ir.IntegerType.get_signless(32)
    cst = lambda v: arith.ConstantOp(i32, v).result

    def move(source, begin, dest, to):
        for r, size in _registers(rows, part):
            here, there = ([zero, arith.AddIOp(v, const_index(r)).result] for v in (begin, to))
            vec = ir.VectorType.get([size], elt)
            transfer_write(transfer_read(vec, source, here, zero_of(elt), True), dest, there, True)
    with ir.InsertionPoint(op), op.location:
        src, init, zero = bank_view(src, lanes), bank_view(init, lanes), const_index(0)
        staged, copies = (bank_view(build_a_scratchpad_alloc(func, [1, n * rows], elt), lanes) for _ in range(2))
        flags = build_a_scratchpad_alloc(func, [1, n + 1], i32)
        turn, at_turn = build_serial_loop(ir.InsertionPoint(op), count // n)
    with at_turn, op.location:
        first = arith.MulIOp(turn, const_index(n)).result
        for i in range(n):
            move(src, arith.MulIOp(arith.AddIOp(first, const_index(i)).result, const_index(rows)).result,
                 staged, const_index(i * rows))

        def place(i):
            p = memref.LoadOp(index, [zero, arith.AddIOp(first, const_index(i)).result]).result
            return arith.TruncIOp(i32, p).result if elem_bits(p.type) > 32 else p
        places = [place(i) for i in range(n)]
        inside = [arith.CmpIOp(arith.CmpIPredicate.ult, p, cst(depth // rows)).result for p in places]
        for i, last in enumerate(_build_last_writers(places, inside, flags)):
            memref.StoreOp(cst(1), flags, [zero, last])
            move(staged, const_index(i * rows), copies, const_index(i * rows))
        _build_copy_back(copies, init, place, n, depth // rows, lambda p: arith.MulIOp(p, cst(rows)).result, flags, rows,
                         depth, vlen)
    op.erase()


def _build_private_scatter(place, n, pop, own, init, copies, table, flags, vec, lanes, depth, vlen):
    """One trip of XLA's unrolled scatter: element i writes its register of `init` to its own copy, from the copy of
    the last earlier element of that register (`table` holds where) or from `init`, and `flags` that copy as replaced.
    Each copy then goes back to `init` (_build_copy_back)."""
    from mlir.dialects import arith, memref, vector
    i32, index, elt = ir.IntegerType.get_signless(32), ir.IndexType.get(), vec.element_type
    rows, zero, places = vec.shape[0], const_index(0), [place(i) for i in range(n)]
    cst = lambda v: arith.ConstantOp(i32, v).result
    as_index = lambda v: arith.IndexCastOp(index, v).result
    same = lambda a, b: arith.CmpIOp(arith.CmpIPredicate.eq, a, b).result
    size, ivec = depth * lanes, own.type
    inside = [arith.CmpIOp(arith.CmpIPredicate.ult, p, cst(size)).result for p in places]
    group = [arith.AndIOp(arith.ShRUIOp(p, cst(lanes.bit_length() - 1)).result, cst(-rows)).result for p in places]
    row = [arith.AndIOp(g, cst(depth - rows)).result for g in group]
    memref.StoreOp(cst(0), table, [zero, zero])
    for i, last in enumerate(_build_last_writers(group, inside, flags)):
        fresh = same(last, zero)
        at = memref.LoadOp(table, [zero, last]).result
        memref.StoreOp(cst(i * rows), table, [zero, const_index(i + 1)])
        memref.StoreOp(cst(1), flags, [zero, last])
        there, copied = (transfer_read(vec, view, [zero, as_index(start)], zero_of(elt), True)
                         for view, start in ((init, row[i]), (copies, at)))
        fresh = vector.BroadcastOp(ir.VectorType.get([rows], ir.IntegerType.get_signless(1)), fresh).result
        old = arith.SelectOp(fresh, there, copied).result
        within = arith.SubIOp(places[i], arith.MulIOp(row[i], cst(lanes)).result).result
        named = same(own, vector.BroadcastOp(ivec, within).result)
        transfer_write(arith.SelectOp(named, pop(), old).result, copies, [zero, const_index(i * rows)], True)
    _build_copy_back(copies, init, place, n, size, lambda p: arith.AndIOp(
        arith.ShRUIOp(p, cst(lanes.bit_length() - 1)).result, cst(-rows)).result, flags, rows, depth, vlen)


def _build_last_writers(places, inside, flags):
    """For each of `places`, one more than the number of the last earlier one that is the same and `inside`, 0 where
    there is none: the exponent of a float whose bits say which are, as this machine selects by a branch. `flags`,
    cleared."""
    from mlir.dialects import arith, memref
    i32, f32 = ir.IntegerType.get_signless(32), ir.F32Type.get()
    cst = lambda v: arith.ConstantOp(i32, v).result
    bit = lambda which, at: arith.ShLIOp(arith.ExtUIOp(i32, which).result, cst(at)).result
    valid = one = cst(1)
    for i, there in enumerate(inside[:-1]):
        valid = arith.OrIOp(valid, bit(there, i + 1)).result
    last = [const_index(0)]
    for i, place in enumerate(places[1:], 1):
        found = one
        for e in range(i):
            again = arith.CmpIOp(arith.CmpIPredicate.eq, place, places[e]).result
            found = arith.OrIOp(found, bit(again, e + 1)).result
        number = arith.SIToFPOp(f32, arith.AndIOp(found, valid).result).result
        exponent = arith.ShRUIOp(arith.BitcastOp(i32, number).result, cst(23)).result
        last.append(arith.IndexCastOp(ir.IndexType.get(), arith.SubIOp(exponent, cst(127)).result).result)
    for i in range(1, len(places) + 1):
        memref.StoreOp(cst(0), flags, [const_index(0), const_index(i)])
    return last


def _build_copy_back(copies, init, place, n, count, row_of, flags, rows, depth, vlen):
    """Each of the `n` `copies`, `rows` rows apiece, stored where `row_of` puts its `place` of `count`, as XLA writes a
    copy whose length only the run knows: none past its start, which is `depth` if the place is outside or its flag
    (`flags`, from 1) is set; else one of less than a register at once, and any other by a loop over the whole registers
    and a masked copy of the rows behind them. A 64-bit element is two arrays there, a copy each."""
    from mlir.dialects import arith, memref, scf, vector
    i32, index, elt = ir.IntegerType.get_signless(32), ir.IndexType.get(), ir.MemRefType(copies.type).element_type
    step, zero = min(rows, vlen // elem_bits(elt)), const_index(0)
    part, cst = ir.VectorType.get([step], elt), lambda v: arith.ConstantOp(i32, v).result
    piece = max(step, rows // max(1, elem_bits(elt) // 32))
    for i in range(n):
        for begin in range(0, rows, piece):
            replaced, at = memref.LoadOp(flags, [zero, const_index(i + 1)]).result, place(i)
            within = arith.AndIOp(at, cst(count - 1)).result
            outside = arith.ExtUIOp(i32, arith.CmpIOp(arith.CmpIPredicate.ne, at, within).result).result
            gone = arith.CmpIOp(arith.CmpIPredicate.ne, arith.OrIOp(replaced, outside).result, cst(0)).result
            start = arith.SelectOp(gone, cst(depth), row_of(within)).result
            left = arith.MinSIOp(arith.SubIOp(cst(depth), start).result, cst(piece)).result
            to = arith.AddIOp(arith.IndexCastOp(index, start).result, const_index(begin)).result
            here = const_index(i * rows + begin)

            def copy(at, mask=None):
                there, back = (arith.AddIOp(v, at).result for v in (here, to))
                transfer_write(transfer_read(part, copies, [zero, there], zero_of(elt), True), init, [zero, back], True,
                               mask)
            with _when(arith.CmpIPredicate.ne, left, cst(0)):
                if step < vlen // elem_bits(elt):
                    copy(zero)
                    continue
                whole = arith.AndIOp(left, cst(-step)).result
                loop = scf.ForOp(zero, arith.IndexCastOp(index, whole).result, const_index(step))
                loop.operation.attributes[TILE_CONTROL] = ir.UnitAttr.get()
                with ir.InsertionPoint(loop.body):
                    copy(loop.induction_variable)
                    scf.YieldOp([])
                behind = arith.AndIOp(left, cst(step - 1)).result
                with _when(arith.CmpIPredicate.ne, behind, cst(0)):
                    some = vector.CreateMaskOp(ir.VectorType.get([step], ir.IntegerType.get_signless(1)),
                                               [arith.IndexCastOp(index, behind).result]).result
                    copy(arith.IndexCastOp(index, whole).result, some)


def _when(predicate, a, b):
    """The insertion point of what is done if `a` `predicate` `b`."""
    from mlir.dialects import arith, scf
    branch = scf.IfOp(arith.CmpIOp(predicate, a, b).result)
    branch.operation.attributes[TILE_CONTROL] = ir.UnitAttr.get()
    with ir.InsertionPoint(branch.then_block):
        scf.YieldOp([])
    return ir.InsertionPoint.at_block_terminator(branch.then_block)


def _set_source_lane(lane):
    """Every lane reads lane `lane` in the permutes pushed next."""
    from mlir.dialects import arith, vector
    i32, i64 = ir.IntegerType.get_signless(32), ir.IntegerType.get_signless(64)
    XluSetPatternOp(vector.BroadcastOp(ir.VectorType.get([1], i32), arith.IndexCastOp(i32, lane).result).result,
                    arith.ConstantOp(i64, a64(1)).result)


def _build_scalars(source, numbers, first, chunk, used, lanes, vlen, cap):
    """Rows `first` .. `first` + `chunk` of `source` copied to every lane's `numbers` as 32-bit integers, lane l's from
    element l * `chunk`: a scalar load reads what lane 0 holds. For indices made by the kernel itself or too many
    for the prologue's copy; the v6e moves these to its scalar memory by DMA."""
    from mlir.dialects import arith
    ielt, i32 = ir.MemRefType(source.type).element_type, ir.IntegerType.get_signless(32)
    i64, zero, bits = ir.IntegerType.get_signless(64), const_index(0), elem_bits(ielt)
    narrow = ir.VectorType.get([chunk], i32)
    v = transfer_read(ir.VectorType.get([chunk], ielt), bank_view(source, lanes), [zero, first], zero_of(ielt), True)
    if not isinstance(ielt, ir.IntegerType):
        v = bitcast(v, ir.VectorType.get([chunk], ir.IntegerType.get_signless(bits)))
    if bits != 32:
        v = (arith.TruncIOp if bits > 32 else arith.ExtSIOp)(narrow, v).result
    ahead = _pushed_ahead(used, cap // chunk)
    block, at_block = build_trip_loop(ir.InsertionPoint.current, -(-used // ahead))
    with at_block:
        base = arith.MulIOp(block, const_index(ahead)).result
        j, at_push = build_trip_loop(ir.InsertionPoint.current, ahead)
        with at_push:
            _set_source_lane(arith.AddIOp(base, j).result)
            XluPushOp(v, arith.ConstantOp(i64, a64(chunk)).result, "permute", last=True)
        j, at_pop = build_trip_loop(ir.InsertionPoint.current, ahead)
        with at_pop:
            lane = arith.AddIOp(base, j).result
            transfer_write(build_pop(chunk, 32, vlen, "permute"), numbers,
                           [zero, arith.MulIOp(lane, const_index(chunk)).result], True)
