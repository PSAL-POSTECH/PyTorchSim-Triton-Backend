"""place_waits: every transfer, async since convert-tts-to-pytorchsim made it, takes its
semaphore and its wait where the tile is first needed (whole-tile loads started together: where the first is),
among the final readers (once the target's ops are its unit ops, before the descriptor cuts a transfer);
of loads started one after another, one needed sooner starts before those no smaller than it;
a store in flight is waited before a buffer of it is freed. A wait names every buffer its transfers touch
(verify_wait_buffers)."""

import math

from ....dialect import pytorchsim
from ....support.bank_layout import in_scratchpad
from ....support.ir_utils import elem_bytes, ends_lifetime, is_memref, name_of, op_of, reads_through_this_operand
from ....support.ir_utils import trip_count, walk, writes_through_this_operand

_LOOP_OPS = ("scf.for", "affine.for", "scf.while")
_BRANCH_OPS = ("scf.if", "scf.index_switch")


def run(module, **_):
    """Each transfer's semaphore, and its wait where the tile is first needed (or, for a store, before the first
    free of a buffer it touches), naming the buffers the transfer touches."""
    from mlir.dialects import arith
    from mlir.ir import IndexType, InsertionPoint, IntegerAttr
    order, transfers, anchors, carried = _get_needs(module)
    if _start_in_order_of_need(transfers, [c or a for a, c in zip(anchors, carried)], order):
        order, transfers, anchors, carried = _get_needs(module)
    slots, per_func = [], {}
    for _i, op in transfers:
        key = str(_get_func(op).attributes["sym_name"])
        slots.append(per_func.get(key, 0))
        per_func[key] = slots[-1] + 1

    def index(n):
        with InsertionPoint.at_block_begin(entry):
            return arith.ConstantOp(IndexType.get(), IntegerAttr.get(IndexType.get(), n)).result

    anchors = _join_whole_loads(transfers, [None if c else a for a, c in zip(anchors, carried)], order)
    anchors = [c or a for a, c in zip(anchors, carried)]
    for (at, op), slot, anchor in zip(transfers, slots, anchors):
        tx = op.operation.opview
        entry = _get_func(op).regions[0].blocks[0]
        slot_v = index(slot)
        op.operands[pytorchsim.operand_number(op, "semaphore")] = slot_v
        moved = math.prod(pytorchsim.moved_shape(tx))
        if anchor is None and not pytorchsim.is_load(tx):
            _wait_before_the_free(op, tx, at, order, slot_v, moved, index)
            continue
        if anchor is None:
            continue
        _wait_at(op, anchor, slot_v, moved, index, tx)


def _get_needs(module):
    """Every op's place in program order, the transfers with theirs, and per transfer its _first_need and its
    _next_trip_need."""
    order, transfers, users = {}, [], {}
    for i, op in enumerate(walk(module.operation)):
        order[op] = i
        if name_of(op) == pytorchsim.TransferOp.OPERATION_NAME:
            transfers.append((i, op))
    anchors = [_first_need(op.operation.opview, at, order, users) for at, op in transfers]
    carried = [_next_trip_need(op, at, order, users, anchor) for (at, op), anchor in zip(transfers, anchors)]
    return order, transfers, anchors, carried


def _start_in_order_of_need(transfers, needs, order):
    """Each run of loads with only effect-free ops between them put, where its last one stands, in _by_need's order:
    the DMA moves them one behind another, so a tile needed later would hold back one needed sooner. A load of a
    scratchpad buffer the run already touches begins another run. Whether any load moved."""
    needed = {op: order[_out_of_loops_without(need, op)] for (_, op), need in zip(transfers, needs)
              if need is not None and pytorchsim.is_load(op)}
    moved = False
    for block in dict.fromkeys(op.operation.block for op in needed):
        ops = [op_of(o) for o in block.operations]
        for run in _get_load_runs(ops, needed):
            by_need = _by_need(run, needed)
            if by_need == run:
                continue
            after = ops[ops.index(run[-1]) + 1]
            for op in by_need:
                op.move_before(after)
            moved = True
    return moved


def _by_need(loads, needed):
    """`loads` with each ahead of those before it that are needed later and no smaller; one ahead of a smaller load
    would hold that back for longer than it saves itself."""
    ordered = []
    for op in loads:
        at = len(ordered)
        while at and needed[op] < needed[ordered[at - 1]] and _get_bytes(op) <= _get_bytes(ordered[at - 1]):
            at -= 1
        ordered.insert(at, op)
    return ordered


def _get_bytes(load):
    """The bytes of the whole tile `load` moves."""
    tx = load.operation.opview
    return math.prod(pytorchsim.moved_shape(tx)) * elem_bytes(tx.sram.type.element_type)


def _get_load_runs(ops, needed):
    """The runs of _start_in_order_of_need among a block's `ops`, as lists of two loads or more; `needed` holds the
    loads that may stand in one."""
    runs, run, touched = [], [], set()
    for op in ops:
        if op in needed:
            buffers = {b for b in pytorchsim.transfer_buffers(op) if in_scratchpad(b.type)}
            if buffers & touched:
                runs.append(run)
                run, touched = [], set()
            run.append(op)
            touched |= buffers
        elif not pytorchsim.is_memory_effect_free(op):
            runs.append(run)
            run, touched = [], set()
    return [r for r in runs + [run] if len(r) > 1]


def _first_need(tx, at, order, users):
    """The first op after the transfer at `at` that reads its tile (a load) or writes it (a store); `users`
    holds each tile's users in program order, walked once for every transfer of that tile."""
    mvin = pytorchsim.is_load(tx)
    found = users.get(tx.sram)
    if found is None:
        found = users.setdefault(tx.sram, _find_tile_users(tx.sram, -1, order))
    return next((user for i, user, use in found if i > at
                 and (reads_through_this_operand if mvin else writes_through_this_operand)(user, use)), None)


def _next_trip_need(op, at, order, users, anchor):
    """The end of the loop's body for a load whose tile the loop's next trip reads before anything else fills it,
    no later op of this trip reading it (a tile loaded ahead for the next trip); None for any other transfer."""
    loop = _get_loop(op)
    tx = op.operation.opview
    if loop is None or not pytorchsim.is_load(tx) or (anchor is not None and _is_inside(anchor, loop)):
        return None
    first = next(((i, user, use) for i, user, use in users[tx.sram] if _is_inside(user, loop)), None)
    if first is None or first[0] >= at or not reads_through_this_operand(*first[1:]):
        return None
    return _get_body_end(loop, op)


def _join_whole_loads(transfers, anchors, order):
    """Loads of whole tiles (no chunk_sizes) started in one block before any of them is read are one step's
    operands: each is waited where the first of them is needed. A load that is itself that first read (a gather
    reading another's indices) starts after it, so it is no operand of that step. In a block that drives a unit
    schedule_unit_instructions moves each wait on to what first needs its own load."""
    out, group = list(anchors), []

    def close():
        if group:
            first = min((anchors[i] for i in group), key=lambda a: order[a])
            for i in group:
                out[i] = first
        group.clear()

    for i, (at, op) in enumerate(transfers):
        tx = op.operation.opview
        if not pytorchsim.is_load(tx) or tx.chunk_sizes is not None or anchors[i] is None:
            continue
        if group and (op.operation.parent != transfers[group[0]][1].operation.parent
                      or at >= min(order[anchors[j]] for j in group)):
            close()
        group.append(i)
    close()
    return out


def _wait_at(op, anchor, slot_v, moved, index, tx):
    from mlir.ir import InsertionPoint
    where, trips = _place_wait(op, anchor)
    if trips:
        num = index(moved * trips)
        with InsertionPoint(where):
            pytorchsim.WaitOp(slot_v, num, pytorchsim.transfer_buffers(tx))


def _wait_before_the_free(op, tx, at, order, slot_v, moved, index):
    """A store no later writer waits for: the next trip's writer waits for the trip before, and a wait
    before the first free of a buffer it touches takes what is left in flight; past a loop of no constant
    trip count, each trip's store is waited at the end of that loop's body instead, as a load's wait is
    (_place_wait)."""
    from mlir.ir import InsertionPoint
    buffers = pytorchsim.transfer_buffers(tx)
    frees = [op_of(u.owner) for b in buffers for u in b.uses if ends_lifetime(op_of(u.owner), b)]
    free = min(frees, key=lambda o: order[o], default=None)
    if free is not None and _trips_until(op, free) is None:
        _wait_at(op, free, slot_v, moved, index, tx)
        return
    loop = _get_loop(op)
    war = _find_earlier_writer(tx.sram, at, order, loop) if loop is not None else None
    if war is not None:
        _wait_at(op, war, slot_v, moved, index, tx)
    if free is None:
        return
    trips = _trips_until(op, free)
    if trips:
        num = index(moved if war is not None else moved * trips)
        with InsertionPoint(free):
            pytorchsim.WaitOp(slot_v, num, buffers)


def verify_wait_buffers(module):
    """A RuntimeError for the first wait that leaves out a buffer a transfer on its semaphore touches
    (transfer_buffers): an op on that buffer would be free to pass the wait with the transfer in flight."""
    from ....support.ir_utils import const_int
    signalled, waits = {}, []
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
    for key, op in waits:
        named = {pytorchsim.view_root(b) for b in op.opview.in_flight_buffers}
        for b, transfer in signalled.get(key, {}).items():
            if b not in named:
                raise RuntimeError(f"a wait does not name {b}, which a transfer on its semaphore touches: {op}; "
                                   f"the transfer: {transfer}")


def _trips_until(op, free):
    """How many times `op` runs before `free`: the product of the trip counts of the loops around
    it and not around `free`; None where one of them is not a constant."""
    trips, loop = 1, _get_loop(op)
    while loop is not None and not _is_inside(free, loop):
        n = trip_count(loop)
        if n is None:
            return None
        trips *= n
        loop = _get_loop(loop)
    return trips


def _place_wait(op, anchor):
    """Where the wait for `op` stands and how many of its trips it covers: before `anchor` at `op`'s own loop
    depth when every loop around `op` and not around `anchor` is counted, else at the end of the innermost
    uncounted one's body -- the wait farthest out whose amount is a constant."""
    trips, loop = 1, _get_loop(op)
    while loop is not None and not _is_inside(anchor, loop):
        n = trip_count(loop)
        if n is None:
            return _get_body_end(loop, op), trips
        trips *= n
        loop = _get_loop(loop)
    return _out_of_loops_without(anchor, op), trips


def _out_of_loops_without(where, op):
    """`where` moved out of every loop and branch around it that is not around `op`: a tile moved once is
    not waited for each trip of a loop that reads it, and a branch arm's read does not leave the others'
    reads, or the program's end, unwaited."""
    p = where.parent
    while p is not None and name_of(p) != "func.func":
        if name_of(p) in _LOOP_OPS + _BRANCH_OPS and not _is_inside(op.operation, p):
            where = p
        p = p.parent
    return where


def _get_body_end(loop, op):
    o = op.operation
    while o.parent != loop:
        o = o.parent
    return list(o.block.operations)[-1]


def _find_tile_users(tile, after, order):
    seen, front, hits = set(), [tile], []
    while front:
        for use in front.pop().uses:
            o = op_of(use.owner)
            if o.results and all(is_memref(r) for r in o.results):
                for r in o.results:
                    if r not in seen:
                        seen.add(r)
                        front.append(r)
                continue
            i = order.get(o)
            if i is not None and i > after:
                hits.append((i, o, use))
    return sorted(hits, key=lambda h: h[0])


def _find_earlier_writer(tile, at, order, loop):
    got = [(i, user) for i, user, use in _find_tile_users(tile, -1, order)
           if i < at and _is_inside(user, loop) and writes_through_this_operand(user, use)]
    return min(got, key=lambda g: g[0])[1] if got else None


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


def _is_inside(op, loop):
    p = op
    while p is not None and p != loop:
        p = p.parent
    return p is not None
