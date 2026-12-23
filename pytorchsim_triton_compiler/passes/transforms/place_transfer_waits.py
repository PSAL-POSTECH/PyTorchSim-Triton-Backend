"""pytorchsim-place-transfer-waits: every transfer, async since convert-tts-to-pytorchsim made it, takes its
semaphore and its wait where the tile is first needed (whole-tile loads started together: where the first is),
among the final readers (once the target's ops are instructions, before the descriptor cuts a transfer);
a store in flight is waited before its free. A transfer under a branch arm is waited in that arm: a user in
another arm, which no run reaches with it, is not where it is needed, and a wait past the branch would stand for
the arms that never started it."""

import math

from ...dialect import pytorchsim
from ..utils.ir_utils import ends_lifetime, is_memref, name_of, never_together, op_of, reads_through_this_operand
from ..utils.ir_utils import trip_count, walk, writes_through_this_operand
from .. import pass_name

NAME = pass_name(__name__)

MARKERS = (pytorchsim.TransferOp.OPERATION_NAME,)

_LOOP_OPS = ("scf.for", "affine.for", "scf.while")
_BRANCH_OPS = ("scf.if", "scf.index_switch")


def run(module, subtarget=None, **_):
    """Each transfer's semaphore, and its wait where the tile is first needed (or, for a store, before its
    buffer's free), landing in the buffer the transfer's tile is a view of."""
    from mlir.dialects import arith
    from mlir.ir import IndexType, InsertionPoint, IntegerAttr
    order, transfers = {}, []
    for i, op in enumerate(walk(module.operation)):
        order[op] = i
        if name_of(op) == pytorchsim.TransferOp.OPERATION_NAME:
            transfers.append((i, op))
    slots, per_func, keyed = [], {}, {}
    for _i, op in transfers:
        key = str(_get_func(op).attributes["sym_name"])
        pipe = _pipeline_key(op)
        if pipe is not None and (key, pipe) in keyed:
            slots.append(keyed[(key, pipe)])
            continue
        slots.append(per_func.get(key, 0))
        per_func[key] = slots[-1] + 1
        if pipe is not None:
            keyed[(key, pipe)] = slots[-1]

    def index(n):
        with InsertionPoint.at_block_begin(entry):
            return arith.ConstantOp(IndexType.get(), IntegerAttr.get(IndexType.get(), n)).result

    users, sems = {}, {}
    own = [(at, op) for at, op in transfers if _pipeline_key(op) is None]
    lanes = subtarget.vector_lanes if subtarget is not None else None
    anchors = [_first_need(op.operation.opview, at, order, users, lanes) for at, op in own]
    anchors = iter(_join_whole_loads(own, anchors, order))
    for (at, op), slot in zip(transfers, slots):
        tx = op.operation.opview
        entry = _get_func(op).regions[0].blocks[0]
        slot_v = _index_in(_get_func(op), slot, sems)
        op.operands[pytorchsim.operand_number(op, "sem")] = slot_v
        if _pipeline_key(op) is not None:
            continue
        anchor = next(anchors)
        moved = math.prod(pytorchsim.moved_shape(tx))
        if anchor is None and not pytorchsim.is_load(tx):
            _wait_before_the_free(op, tx, at, order, slot_v, moved, index)
            continue
        if anchor is None:
            continue
        if not pytorchsim.is_load(tx):
            loop, trips = _wrapping_writer_loop(op, tx, at, order, anchor)
            if loop is not None:
                from mlir.ir import InsertionPoint
                with InsertionPoint(_get_body_end(loop, op)):
                    pytorchsim.WaitOp(slot_v, index(moved * trips), [pytorchsim.view_root(tx.sram)])
                continue
        _wait_at(op, anchor, slot_v, moved, index, tx)
    _key_pipelined_waits(module, keyed, sems)


def _pipeline_key(op):
    """The semaphore key pytorchsim-pipeline-loads gave a load or wait, or None: its loads of one key share a
    semaphore, and it placed their waits itself."""
    from mlir.ir import IntegerAttr
    from .pipeline_loads import PIPELINE_KEY
    attrs = op.operation.attributes
    return IntegerAttr(attrs[PIPELINE_KEY]).value if PIPELINE_KEY in attrs else None


def _key_pipelined_waits(module, keyed, sems):
    """Each wait pytorchsim-pipeline-loads placed waits the semaphore of its key's loads, the same value its loads
    signal (sems: one constant per function and semaphore number)."""
    for op in walk(module.operation):
        if name_of(op) != pytorchsim.WaitOp.OPERATION_NAME or _pipeline_key(op) is None:
            continue
        func = _get_func(op)
        key = (str(func.attributes["sym_name"]), _pipeline_key(op))
        if key not in keyed:
            raise RuntimeError(f"a pipelined wait whose key no load carries: {op}")
        op.operands[pytorchsim.operand_number(op, "sem")] = _index_in(func, keyed[key], sems)


def _index_in(func, n, made):
    """The index constant n at the top of func, made once per (func, n) in made: keyed by the function's name, as
    the Python objects of a block or op are made anew at each access (their id names no op)."""
    from mlir.dialects import arith
    from mlir.ir import IndexType, InsertionPoint, IntegerAttr, Location
    key = (str(func.attributes["sym_name"]), n)
    if key not in made:
        with InsertionPoint.at_block_begin(func.regions[0].blocks[0]), Location.unknown():
            made[key] = arith.ConstantOp(IndexType.get(), IntegerAttr.get(IndexType.get(), n)).result
    return made[key]


def _first_need(tx, at, order, users, lanes=None):
    """The first op after the transfer at `at` that reads its tile (a load) or writes it (a store), among those
    a run can reach with it (never_together); `users` holds each tile's users in program order, walked once for
    every transfer of that tile."""
    mvin = pytorchsim.is_load(tx)
    found = users.get(tx.sram)
    if found is None:
        found = users.setdefault(tx.sram, _find_tile_users(tx.sram, -1, order))
    moved = None if mvin or not lanes else _bank_span(tx, lanes)
    return next((user for i, user, use in found if i > at and not never_together(user, tx)
                 and (reads_through_this_operand if mvin else writes_through_this_operand)(user, use)
                 and not (moved is not None and _writes_outside(user, use, moved, tx.sram))), None)


def _bank_span(tx, lanes):
    """[first, last] of the offsets inside each lane's bank a store reads from, when its tile is a box of a
    whole buffer from a start stated by constants -- axis 0 across the machine's `lanes`, a lane-full further
    on one axis-0 stride deeper in each bank: what a write elsewhere in the bank cannot change; else None."""
    from mlir.ir import ShapedType
    from ..utils.bank_layout import bank_strides, lane_fulls
    from ..utils.ir_utils import producer
    if tx.index is not None or tx.cut is not None or tx.piece_box is not None or tx.element_masked:
        return None
    alloc = producer(tx.sram)
    if alloc is None or name_of(alloc) != "memref.alloc":
        return None
    start = _const_index(tx.sram_idx)
    shape = list(ShapedType(tx.sram.type).shape)
    box = pytorchsim.moved_shape(tx)
    if start is None or not shape or len(box) != len(shape):
        return None
    strides = bank_strides(tx.sram)
    per_lane = [lane_fulls(box[0], lanes)] + list(box[1:])
    return start, start + sum((n - 1) * st for n, st in zip(per_lane, strides))


def _writes_outside(user, use, span, sram):
    """Whether `user` is a vector write, through a bank view of the store's whole buffer, of one lane's run
    at constant bank offsets wholly outside `span`, the offsets the store reads."""
    from mlir.ir import VectorType
    from ..utils.ir_utils import producer, strides_and_offset
    if name_of(user) != "vector.transfer_write" or use.operand_number != 1:
        return False
    view = producer(user.operands[1])
    if view is None or not pytorchsim.is_bank_view(view) or view.operands[0] != sram:
        return False
    so = strides_and_offset(user.operands[1])
    t = user.operands[0].type
    idx = list(user.operands)[2:]
    if so is None or so[1] != 0 or not isinstance(t, VectorType) or len(VectorType(t).shape) != 1 or len(idx) != 2 \
            or _const_index(idx[0]) != 0:
        return False
    at = _const_index(idx[1])
    if at is None:
        return False
    last = at + VectorType(t).shape[0] - 1
    return last < span[0] or at > span[1]


def _const_index(v):
    """The value of an index made of constants by adds, subtracts, multiplies and affine.apply, else None."""
    from ..utils.ir_utils import const_int, producer
    c = const_int(v)
    if c is not None:
        return c
    o = producer(v)
    if o is not None and name_of(o) == "affine.apply":
        return _const_apply(o)
    if o is None or name_of(o) not in ("arith.addi", "arith.subi", "arith.muli"):
        return None
    a, b = _const_index(o.operands[0]), _const_index(o.operands[1])
    if a is None or b is None:
        return None
    return a + b if name_of(o) == "arith.addi" else a - b if name_of(o) == "arith.subi" else a * b


def _join_whole_loads(transfers, anchors, order):
    """Loads of whole tiles (no subtile_size) started in one block before any of them is read are one step's
    operands: each is waited where the first of them is needed, so compute never overlaps a step's own loads;
    only a subtiled load overlaps the compute, as a pipeline does. A load that is itself that first read (a
    gather reading another's indices) starts after it, so it is no operand of that step."""
    out, group = list(anchors), []

    def close():
        if group:
            first = min((anchors[i] for i in group), key=lambda a: order[a])
            for i in group:
                out[i] = first
        group.clear()

    for i, (at, op) in enumerate(transfers):
        tx = op.operation.opview
        if not pytorchsim.is_load(tx) or tx.subtile_size is not None or anchors[i] is None:
            continue
        if group and (op.operation.parent != transfers[group[0]][1].operation.parent
                      or at >= min(order[anchors[j]] for j in group)):
            close()
        group.append(i)
    close()
    return out


def _wrapping_writer_loop(op, tx, at, order, anchor):
    """(loop, trips of the loops inside it around the store) for the innermost counted loop around store
    `op`, and not around its first later writer `anchor`, whose body writes the tile before the store: its
    next trip's write comes before `anchor`, so each trip's store is waited at the end of that loop's body.
    (None, None) when there is none."""
    trips, loop = 1, _get_loop(op)
    while loop is not None and not _is_inside(anchor, loop):
        n = trip_count(loop)
        if n is None:
            return None, None
        if n > 1 and _find_earlier_writer(tx.sram, at, order, loop) is not None:
            return loop, trips
        trips *= n
        loop = _get_loop(loop)
    return None, None


def _wait_at(op, anchor, slot_v, moved, index, tx):
    from mlir.ir import InsertionPoint
    where, trips = _in_its_arm(op, *_place_wait(op, anchor))
    if trips:
        num = index(moved * trips)
        with InsertionPoint(where):
            pytorchsim.WaitOp(slot_v, num, [pytorchsim.view_root(tx.sram)])


def _wait_before_the_free(op, tx, at, order, slot_v, moved, index):
    """A store no later writer waits for: the next trip's writer waits for the trip before, and a wait
    before its buffer's free takes what is left in flight -- at the end of the store's branch arm when it is
    in one (_in_its_arm); past a loop of no constant trip count, each trip's store is waited at the end of
    that loop's body instead, as a load's wait is (_place_wait)."""
    from mlir.ir import InsertionPoint
    root = pytorchsim.view_root(tx.sram)
    free = next((op_of(u.owner) for u in root.uses if ends_lifetime(op_of(u.owner), root)), None)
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
    # What a loop's next trip does not wait for is waited once, in the arm the store is in.
    where, trips = (free, trips) if war is not None else _in_its_arm(op, free, trips)
    if trips:
        num = index(moved if war is not None else moved * trips)
        with InsertionPoint(where):
            pytorchsim.WaitOp(slot_v, num, [root])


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


def _in_its_arm(op, where, trips):
    """(`where`, `trips`), or, when a branch arm is around `op` and not around `where`, the end of the innermost
    such arm and the trips `op` makes in it: a run that takes another arm never started the transfer, and a run
    that takes this one has it waited before the arm ends."""
    n, o = 1, op.operation
    p = o.parent
    while p is not None and name_of(p) != "func.func" and not _is_inside(where, p):
        if name_of(p) in _BRANCH_OPS:
            return list(op_of(o).block.operations)[-1], n
        if name_of(p) in _LOOP_OPS:
            count = trip_count(p)
            if count is None:
                break
            n *= count
        o, p = p, p.parent
    return where, trips


def _out_of_loops_without(where, op):
    """`where` moved out of every loop and branch around it that is not around `op`: a tile moved once is
    not waited for each trip of a loop that reads it, and a branch arm's read does not leave the others'
    reads, or the work-item's end, unwaited."""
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


def _const_apply(o):
    """The value of an affine.apply of one result whose operands are all such indices, else None."""
    from mlir.ir import AffineMapAttr
    from ..utils.ir_utils import eval_affine
    m = AffineMapAttr(o.attributes["map"]).value
    vals = [_const_index(x) for x in o.operands]
    if len(m.results) != 1 or None in vals:
        return None
    return eval_affine(m.results[0], vals[:m.n_dims], vals[m.n_dims:])
