"""place_waits: every transfer, async since convert-tts-to-pytorchsim made it, takes its
semaphore and its wait where the tile is first needed (whole-tile loads started together: where the first is),
among the final readers (once the target's ops are its unit ops, before the descriptor cuts a transfer);
transfers start in the order the program states them;
one a loop's next trip needs is waited there, on one semaphore with the load ahead of the loop that the first trip needs;
one nothing needs is waited before its function returns. What needs a transfer is looked up by the buffer, through
every view of it, and in the order the ops run: later in its trip, then in the next trips of the loops around it; what
writes other bytes of a store's tile does not need it (_lie_apart).
A wait names every buffer its transfers touch, and one runs behind every transfer (verify_waits)."""

import math
from collections import namedtuple

from ....contract import machine
from ....dialect import pytorchsim
from ....support.bank_layout import allocate_in, is_a_scratchpad_alloc
from ....support.descriptor import read_subview
from ....support.ir_utils import (
    BRANCH_OPS, const_int, elem_bytes, get_op_in_block, is_memref, loop_bounds, name_of, op_of, producer,
    reads_through_this_operand, strides_and_offset, trip_count, walk, within, writes_through_this_operand)
from ...common.verify_scratchpad_containment import Ranges, get_span
from ...target_independent.mark_runtime_attributes import VALUE

_LOOP_OPS = ("scf.for", "affine.for", "scf.while")
_WINDOW = "memref.reinterpret_cast"

_Use = namedtuple("_Use", "at op buffer reads writes")    # an op's place in program order, and what it does to a buffer


def run(module, **_):
    """Each transfer's semaphore, and its wait where the tile is first needed, or before the function returns where
    nothing needs it, naming the buffers the transfer touches; one allocated in a block the wait stands outside of is
    allocated in the wait's, as the transfer is in flight past the end of its own."""
    from mlir.ir import InsertionPoint
    _sink_scalar_reads(module)
    uses, transfers, anchors, carried = _get_needs(module)
    slots, per_func, handed = [], {}, _get_handed_on(transfers, anchors, uses)
    for _i, op in transfers:
        key = str(_get_func(op).attributes["sym_name"])
        slots.append(per_func.get(key, 0))
        per_func[key] = slots[-1] + 1
    ahead = {before: i for i, (before, _) in handed.items()}
    slots = [slots[ahead.get(i, i)] for i in range(len(slots))]

    anchors = _join_whole_loads(transfers, [None if c or i in ahead else a for i, (a, c) in
                                            enumerate(zip(anchors, carried))], uses.order)
    anchors = [c or a for a, c in zip(anchors, carried)]
    for i, ((at, op), slot, anchor) in enumerate(zip(transfers, slots, anchors)):
        tx = op.operation.opview
        slot_v = _build_index(_get_func(op), slot)
        op.operands[pytorchsim.operand_number(op, "semaphore")] = slot_v
        moved = math.prod(pytorchsim.moved_shape(tx))
        anchor = anchor or _get_body_end(_get_func(op), op)
        both = [tx, transfers[handed[i][0]][1].operation.opview] if i in handed else [tx]
        buffers = list(dict.fromkeys(b for each in both for b in pytorchsim.transfer_buffers(each)))
        if i in ahead:
            waits = []
        elif i in handed:
            waits = [(where, 1) for where in handed[i][1]]
        elif not pytorchsim.is_load(tx):
            waits = _place_store_waits(op, anchor, uses)
        else:
            waits = [_place_wait(op, anchor)]
        for where, trips in waits:
            if trips:
                for buffer in buffers:
                    if is_a_scratchpad_alloc(buffer) and not within(where, op_of(buffer.owner).parent):
                        allocate_in(buffer, op_of(where).block)
                num = _build_index(_get_func(op), moved * trips)
                with InsertionPoint(where):
                    pytorchsim.WaitOp(slot_v, num, buffers)


def wait_for_each(chunks, whole):
    """The transfers `chunks` of one load, of `whole` elements, each on a semaphore of its own, and in the place of a wait
    for the load one for each: what reads the lanes that one of them moves needs no other."""
    from mlir.ir import InsertionPoint
    func, slot = _get_func(chunks[0]), const_int(chunks[0].opview.semaphore)
    ops = [o for o in walk(func) if name_of(o) in (pytorchsim.TransferOp.OPERATION_NAME, pytorchsim.WaitOp.OPERATION_NAME)]
    number = 1 + max(const_int(o.opview.semaphore) for o in ops)
    for k, chunk in enumerate(chunks[1:]):
        chunk.operands[pytorchsim.operand_number(chunk, "semaphore")] = _build_index(func, number + k)
    for wait in ops:
        if name_of(wait) != pytorchsim.WaitOp.OPERATION_NAME or const_int(wait.opview.semaphore) != slot:
            continue
        trips = const_int(wait.opview.amount) // whole
        for chunk in chunks:
            amount = _build_index(func, trips * math.prod(pytorchsim.moved_shape(chunk)))
            with InsertionPoint(wait):
                pytorchsim.WaitOp(chunk.opview.semaphore, amount, list(wait.opview.in_flight_buffers))
        wait.erase()


def _build_index(func, n):
    from mlir.dialects import arith
    from mlir.ir import IndexType, InsertionPoint, IntegerAttr
    with InsertionPoint.at_block_begin(func.regions[0].blocks[0]):
        return arith.ConstantOp(IndexType.get(), IntegerAttr.get(IndexType.get(), n)).result


def _get_needs(module):
    """The _Uses of the module's buffers, the transfers with their places in program order, and per transfer its
    _first_need and its _next_trip_need."""
    order, transfers = {}, []
    for i, op in enumerate(walk(module.operation)):
        order[op] = i
        if name_of(op) == pytorchsim.TransferOp.OPERATION_NAME:
            transfers.append((i, op))
    uses = _Uses(order)
    anchors = [_first_need(op, at, uses) for at, op in transfers]
    carried = [_next_trip_need(op, uses, anchor) for (_, op), anchor in zip(transfers, anchors)]
    return uses, transfers, anchors, carried


def _sink_scalar_reads(module):
    """Each read of a scalar a transfer of its block loads, with the pure ops and records that rest on it, moved down
    to the first op that needs them, for the wait to stand there, those of one op in the order they were read; a buffer
    written twice keeps its read."""
    ops = [op_of(o) for o in walk(module.operation)]
    order = {o: k for k, o in enumerate(ops)}
    loaded = [(tx, [op_of(u.owner) for u in tx.opview.sram.uses if name_of(op_of(u.owner)) == "memref.load"])
              for tx in ops if name_of(tx) == pytorchsim.TransferOp.OPERATION_NAME]
    for tx, reads in sorted(loaded, key=lambda each: min(map(order.get, each[1]), default=0)):
        tile = tx.opview.sram
        writes = [u for u in tile.uses if writes_through_this_operand(op_of(u.owner), u)]
        if not pytorchsim.is_load(tx.opview) or len(reads) != 1 or len(writes) != 1 or reads[0].block != tx.block:
            continue
        ops = [o.operation for o in tx.block.operations]
        ops, rest = ops[ops.index(reads[0]):], {reads[0]}
        for o in ops:
            if any(op_of(v.owner) in rest for v in o.operands if hasattr(v, "result_number")) and (
                    name_of(o) == VALUE or not len(o.regions) and pytorchsim.effects_list(o) == []):
                rest.add(o)
        for o in reversed([o for o in ops if o in rest and o != ops[-1]]):
            uses = {get_op_in_block(op_of(u.owner), o.block) for r in o.results for u in r.uses}
            if not uses:
                continue
            first = next((x.operation for x in o.block.operations if x.operation in uses), None)
            if first is not None:
                o.move_before(first)
class _Uses:
    """Who uses each buffer, and which bytes of it; each is looked up once."""

    def __init__(self, order):
        self.order, self.users, self.ranges, self.spans = order, {}, {}, {}

    def of(self, value):
        """The _Uses of the buffer `value` views, through any view of it, in program order."""
        buffer = pytorchsim.view_root(value)
        if buffer not in self.users:
            self.users[buffer] = _find_users(buffer, self.order)
        return self.users[buffer]

    def lie_apart(self, op, use):
        """Whether the transfer `op` and `use` touch other bytes of `use`'s buffer, whatever trips of the loops around
        them they are in."""
        return _lie_apart(self._get_span(op, use.buffer), self._get_span(use.op, use.buffer))

    def meet_later(self, op, use, loop):
        """Whether `use` in a later trip of `loop` may touch the bytes of its buffer that the transfer `op` touches
        in an earlier one: the bytes of each trip against those of all behind it."""
        trips = trip_count(loop)
        if trips is None:
            return True
        first, _, step = loop_bounds(loop)
        last = first + (trips - 1) * step
        return not all(_lie_apart(self._get_span(op, use.buffer, loop, (at, at)),
                                  self._get_span(use.op, use.buffer, loop, (at + step, last)))
                       for at in range(first, last, step))

    def lie_side_by_side(self, load, other):
        """Whether two loads fill windows of one buffer with no column of its rows in common, whatever trips of the
        loops around them they are in; from its first byte to its last, one may hold the other's."""
        (steps, columns), (other_steps, other_columns) = self._get_columns(load), self._get_columns(other)
        return steps == other_steps and _lie_apart(columns, other_columns)

    def _get_columns(self, load):
        """((the strides of the window `load` fills, its elements' width), [lo, hi) of its columns in a row, what a lane
        holds of one round of the lanes); None for the latter where it may start in two rows or runs into the next."""
        from mlir.ir import MemRefType, ShapedType
        tile, at = load.operation.opview.sram, load.operation.opview.sram_offset
        strides, start = strides_and_offset(tile) or ([], None)
        steps, made = (strides, elem_bytes(MemRefType(tile.type).element_type)), producer(tile)
        if not strides or strides[0] != max(strides) or const_int(at) != 0:
            return steps, None
        starts = (start, start)
        if start == ShapedType.get_dynamic_stride_or_offset():
            starts = self._get_ranges(_get_func(load)).of(made.operands[1]) if name_of(made) == _WINDOW else None
        if starts is None or starts[0] // strides[0] != starts[1] // strides[0]:
            return steps, None
        first, last = (x % strides[0] for x in starts)
        end = last + sum((n - 1) * s for n, s in zip(MemRefType(tile.type).shape[1:], strides[1:])) + 1
        return steps, (first, end) if end <= strides[0] else None

    def _get_ranges(self, func, loop=None, counter=None):
        """What the indices of `func` can be, with the counter of `loop` in the range `counter`."""
        key = (func, loop, counter)
        if key not in self.ranges:
            self.ranges[key] = Ranges(func, {loop: counter})
        return self.ranges[key]

    def _get_span(self, op, buffer, loop=None, counter=None):
        """get_span of `op` in `buffer`, with the counter of `loop` in the range `counter`."""
        key = (op, buffer, loop, counter)
        if key not in self.spans:
            known = self._get_ranges(_get_func(op), loop, counter)
            self.spans[key] = get_span(op, buffer, known, machine.VECTORLANE_SIZE)
        return self.spans[key]


def _lie_apart(a, b):
    return None not in (a, b) and (a[1] <= b[0] or b[1] <= a[0])


def _first_need(op, at, uses):
    """The first op after the transfer `op`, at `at`, that conflicts with it (_get_conflicts). An op of another arm of a
    branch around the transfer never runs after it in one trip."""
    behind = (u.op for u in _get_conflicts(op, uses) if u.at > at)
    return next((o for o in behind if not _is_in_another_arm(o, op)), None)


def _get_conflicts(op, uses):
    """The uses, in program order, by other ops than the transfer `op` that read or write what it fills (a load; another
    piece of the tile is no conflict, _fill_apart) or write what it reads (_get_writers)."""
    tx = op.operation.opview
    filled = [u for u in uses.of(tx.sram)
              if (u.reads or u.writes) and not _fill_apart(op, u, uses)] if pytorchsim.is_load(tx) else []
    return sorted((u for u in filled + _get_writers(op, uses) if u.op != op), key=lambda u: u.at)


def _fill_apart(load, use, uses):
    """Whether `use` is a load too, of a part of `load`'s buffer that shares no element with `load`'s: another piece
    of its tile (their subviews), other bytes of the buffer or other columns of its rows."""
    if name_of(use.op) != pytorchsim.TransferOp.OPERATION_NAME or not pytorchsim.is_load(use.op):
        return False
    a, b = read_subview(load.operation) or {}, read_subview(use.op) or {}
    pieces = load.operation.opview.sram == use.op.opview.sram and any(
        a[d][1] <= b[d][0] or b[d][1] <= a[d][0] for d in a.keys() & b.keys())
    return pieces or uses.lie_apart(load, use) or uses.lie_side_by_side(load, use.op)


def _get_writers(op, uses):
    """The uses, in program order, that may write what the transfer `op` reads in the scratchpad: a store's tile, a
    gather's or a scatter's indices."""
    tx = op.operation.opview
    read = [] if pytorchsim.is_load(tx) else [tx.sram]
    if tx.gather_indices is not None:
        read.append(tx.gather_indices)
    return sorted((u for v in read for u in uses.of(v) if u.writes and not uses.lie_apart(op, u)), key=lambda u: u.at)


def _next_trip_need(op, uses, anchor):
    """The end of the body of the innermost loop with an op that conflicts with the load `op`, none behind it in this
    trip: the next trip comes to one with the load in flight (a tile loaded ahead, or read in another arm of a branch
    than `op`'s). None for any other transfer."""
    loop = _get_loop(op) if pytorchsim.is_load(op.operation.opview) else None
    while loop is not None and (anchor is None or not within(anchor, loop)):
        if _get_first_later(op, _get_conflicts(op, uses), loop, uses):
            return _get_body_end(loop, op)
        loop = _get_loop(loop)
    return None


def _get_handed_on(transfers, anchors, uses):
    """{a load in a loop that only the next trip needs: (the load ahead of the loop that fills the same tile for the first
    trip, the ops the wait for the two stands before)}, by their places in `transfers`: what needs the tile first in a
    trip, and what follows the loop, for the last trip's. Waited at the trip's end instead, a tile loaded ahead would keep
    the next trip from what it does on others."""
    handed, loads = {}, [(i, op.operation) for i, (_, op) in enumerate(transfers) if pytorchsim.is_load(op)]
    for i, op in loads:
        loop, tile = _get_loop(op), pytorchsim.view_root(op.opview.sram)
        if anchors[i] is not None or loop is None or name_of(loop) != "scf.for" or op.parent != loop:
            continue
        need = _get_first_later(op, _get_conflicts(op, uses), loop, uses)
        if need is None or not _get_op_of(loop, need).is_before_in_block(op):
            continue
        need, body = _get_op_of(loop, need), list(loop.block.operations)
        before = [j for j, other in loads if other.block == loop.block and other.is_before_in_block(loop)
                  and pytorchsim.view_root(other.opview.sram) == tile
                  and pytorchsim.moved_shape(other.opview) == pytorchsim.moved_shape(op.opview)
                  and anchors[j] is not None and within(anchors[j], loop) and _get_op_of(loop, anchors[j]) == need]
        others = [j for j, other in loads if j != i and within(other, loop)
                  and pytorchsim.view_root(other.opview.sram) == tile and _get_op_of(loop, other) != need]
        if len(before) == 1 and not others:
            handed[i] = before[0], (need, body[body.index(loop) + 1].operation)
    return handed


def _get_first_later(op, conflicts, loop, uses):
    """The first op of `conflicts` that a later trip of `loop` may come to with the transfer `op` in flight."""
    return next((u.op for u in conflicts if within(u.op, loop) and uses.meet_later(op, u, loop)), None)


def _join_whole_loads(transfers, anchors, order):
    """Loads of whole tiles (no chunk_sizes) started in one block before any of them is read are one step's
    operands: each is waited where the first of them is needed. A load that is itself that first read (a gather
    reading another's indices) starts after it, so it is no operand of that step, nor is one first needed in a branch
    the first is not in. In a block that drives a unit
    schedule_unit_instructions moves each wait on to what first needs its own load."""
    out, group = list(anchors), []

    def close():
        if group:
            first = min((anchors[i] for i in group), key=lambda a: order[a])
            for i in group:
                where = _out_of_loops_without(anchors[i], transfers[i][1])
                if name_of(where) not in BRANCH_OPS or within(first, where):
                    out[i] = first
        group.clear()

    for i, (at, op) in enumerate(transfers):
        tx = op.operation.opview
        if not pytorchsim.is_load(tx) or tx.chunk_sizes is not None or anchors[i] is None:
            continue
        if group and (op.operation.block != transfers[group[0]][1].operation.block
                      or at >= min(order[anchors[j]] for j in group)):
            close()
        group.append(i)
    close()
    return out


def _place_store_waits(op, anchor, uses):
    """Where the waits for the store `op` stand and how many of its trips each takes: before `anchor`, its _first_need
    or its function's return; and, in each loop around it that does not hold that op, before the op of the loop's body
    that writes what it reads first or holds the one that does (a branch: the next trip may take any arm), so that only
    the last trip's store is left behind the loop. In a loop of no constant trip count it is waited at the end of each
    trip instead, as a load is (_place_wait)."""
    writers = _get_writers(op, uses)
    waits, trips, loop = [], 1, _get_loop(op)
    while loop is not None and not within(anchor, loop):
        n = trip_count(loop)
        if n is None:
            return waits + [(_get_body_end(loop, op), trips)]
        writer = _get_first_later(op, writers, loop, uses)
        if writer is not None:
            waits.append((_get_op_of(loop, writer), trips))
        else:
            trips *= n
        loop = _get_loop(loop)
    return waits + [(_out_of_loops_without(anchor, op), trips)]


def verify_waits(module):
    """A RuntimeError for the first wait that leaves out a buffer a transfer on its semaphore touches
    (transfer_buffers): an op on that buffer would be free to pass the wait with the transfer in flight; and for the
    first async transfer no wait on its semaphore runs behind (_runs_behind): its buffers' lives would end with it in
    flight. One in a loop of no trip never starts."""
    signalled, waits, transfers = {}, [], []
    for op in walk(module.operation):
        if name_of(op) not in pytorchsim.TRANSFER_OPS + pytorchsim.WAIT_OPS:
            continue
        semaphore = op.opview.semaphore
        slot = const_int(semaphore)
        key = (_get_func(op), semaphore if slot is None else slot)
        if name_of(op) in pytorchsim.WAIT_OPS:
            waits.append((key, op))
        else:
            signalled.setdefault(key, {}).update((b, op) for b in pytorchsim.transfer_buffers(op))
            transfers.append((key, op))
    for key, op in waits:
        named = {pytorchsim.view_root(b) for b in op.opview.in_flight_buffers}
        for b, transfer in signalled.get(key, {}).items():
            if b not in named:
                raise RuntimeError(f"a wait does not name {b}, which a transfer on its semaphore touches: {op}; "
                                   f"the transfer: {transfer}")
    for key, op in transfers:
        if pytorchsim.is_async(op) and not _is_in_a_loop_of_no_trip(op) \
                and not any(_runs_behind(wait, op) for k, wait in waits if k == key):
            raise RuntimeError(f"no wait runs behind an async transfer wherever it ran: {op}")


def _runs_behind(wait, op):
    """Whether `wait` runs after `op` whenever that ran: `op`, or an op that holds it, stands before `wait` in its
    block."""
    op = get_op_in_block(op, wait.block)
    return op is not None and op.is_before_in_block(wait)


def _is_in_a_loop_of_no_trip(op):
    loop = _get_loop(op)
    while loop is not None and trip_count(loop) != 0:
        loop = _get_loop(loop)
    return loop is not None


def _place_wait(op, anchor):
    """Where the wait for `op` stands and how many of its trips it covers: before `anchor` at `op`'s own loop
    depth when every loop around `op` and not around `anchor` is counted and no branch is, else at the end of the
    innermost uncounted one's body, or of the branch's arm: no other arm started the load -- the wait farthest out whose
    amount is a constant."""
    trips, around = 1, op.operation.parent
    while name_of(around) != "func.func" and not within(anchor, around):
        if name_of(around) in _LOOP_OPS + BRANCH_OPS:
            n = trip_count(around) if name_of(around) in _LOOP_OPS else None
            if n is None:
                return _get_body_end(around, op), trips
            trips *= n
        around = around.parent
    return _out_of_loops_without(anchor, op), trips


def _out_of_loops_without(where, op):
    """`where` moved out of every loop and branch around it that is not around `op`: a tile moved once is
    not waited for each trip of a loop that reads it, and a branch arm's read does not leave the others'
    reads, or the program's end, unwaited."""
    p = where.parent
    while p is not None and name_of(p) != "func.func":
        if name_of(p) in _LOOP_OPS + BRANCH_OPS and not within(op.operation, p):
            where = p
        p = p.parent
    return where


def _get_body_end(loop, op):
    return list(_get_op_of(loop, op).block.operations)[-1]


def _get_op_of(around, op):
    """The op of `around`'s own regions that is `op` or holds it."""
    o = op.operation
    while o.parent != around:
        o = o.parent
    return o


def _is_in_another_arm(user, op):
    """Whether `user` stands in another arm of a branch around `op`, of which one trip runs only one, or in the body of
    a while whose condition holds `op`: the condition runs once more than the body."""
    p = op.operation.parent
    while p is not None:
        if name_of(p) in (*BRANCH_OPS, "scf.while") and within(user, p):
            return _get_op_of(p, user).block != _get_op_of(p, op).block
        p = p.parent
    return False


def _find_users(buffer, order):
    """A _Use for every op that takes `buffer` or a view of it, in program order."""
    seen, front, hits = set(), [buffer], []
    while front:
        for use in front.pop().uses:
            o = op_of(use.owner)
            if o.results and all(is_memref(r) for r in o.results):
                for r in o.results:
                    if r not in seen:
                        seen.add(r)
                        front.append(r)
                continue
            hits.append(_Use(order[o], o, buffer, reads_through_this_operand(o, use),
                             writes_through_this_operand(o, use)))
    return sorted(hits, key=lambda u: u.at)


def _get_func(op):
    f = op.operation
    while name_of(f) != "func.func":
        f = f.parent
    return f


def _get_loop(op):
    p = op.operation.parent
    while p is not None and name_of(p) not in _LOOP_OPS:
        p = p.parent
    return p
