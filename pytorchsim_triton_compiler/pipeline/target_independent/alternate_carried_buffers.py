"""pytorchsim-alternate-carried-buffers: a loop that loads the tile of a coming trip into a buffer of its own and ends by
copying each tile it carries into the buffer the trip before reads it in takes its trips by the most buffers a tile of it
goes through instead, each after the first under an `if` there is one, with the buffers one place further round: nothing is
copied but after the loop, when its last trips left the tiles in others' places and something is still to read them."""

from ...dialect.pytorchsim import TransferOp, is_load, is_loop, loop_like, view_root
from ...support.bank_layout import (
    allocate_in, bytes_per_lane, fits_unshared, is_a_scratchpad_alloc, is_a_scratchpad_buffer)
from ...support.ir_utils import (
    const_int, funcs, get_num_stages, indexing_maps, is_get_global, is_memref, next_op, op_of, operand_segments,
    trip_count, walk, within)
from ...support.passes import pass_name
from .bufferize import FOR_ARGS, FOR_INITS

NAME = pass_name(__name__)
MARKERS = ("scf.for",)
_CASTS = ("arith.index_cast", "arith.index_castui", "arith.extsi", "arith.extui", "arith.trunci")

# The most buffers a tile goes round: with more, the copies after the loop would need one beside them.
MOST = 3


def run(module, *, subtarget, **_opts):
    from mlir.ir import Location
    from mlir.passmanager import PassManager
    changed = False
    for func in funcs(module):
        copies = {o: tuple(o.operands) for o in walk(func.operation) if _is_copy(o)}
        for loop in [o for o in walk(func.operation) if o.name == "scf.for"]:
            rings, ends = _get_rings(loop, copies)
            # a buffer every one of the trips uses lives through them all and shares its place with fewer others
            added = sum((_get_trips(rings) - len(ring)) * bytes_per_lane(ring[0].type) for ring in rings)
            if rings and fits_unshared(func, subtarget, added):
                with Location.unknown():
                    _take_trips_together(loop, rings, ends, copies)
                changed = True
    if changed:
        PassManager.parse("builtin.module(func.func(canonicalize,cse))").run(module.operation)
    return module


def _is_copy(o):
    """Whether `o` writes one buffer with what another holds at the same place, as bufferize leaves a copy (_build_copy_into)."""
    if o.name != "linalg.generic" or tuple(operand_segments(o)) != (1, 1):
        return False
    body, maps = o.regions[0].blocks[0], indexing_maps(o)
    first = op_of(next(iter(body.operations)))
    return maps[0] == maps[1] and first.name == "linalg.yield" and first.operands[0] == body.arguments[0]


def _get_rings(loop, copies):
    """(rings, ends): the rings of buffers of `loop`, and the copies that end its body, the last first. A ring runs from the
    buffer a trip reads to the one it makes for a coming trip, which its body allocates; its copies, each buffer's into the
    one before it, end the body and need not be: nothing touches a buffer
    behind the copy that reads it but the one that writes it, so the next trip may as well find every tile a place further
    round. None where no buffer made is loaded (a body held more than once pays for a load, which then runs beside the work on
    the tile before it), the loop holds another or carries a buffer, its step is no constant, its trips are fewer than two,
    the kernel states that more than one is in flight (get_num_stages),
    an iter_arg counts through a cast (_get_counters), or it gathers, which the TOG can state under no branch in a loop
    (mark_runtime_attributes snapshot_of)."""
    ops = [o.operation for o in loop.regions[0].blocks[0].operations][:-1]
    step, trips = const_int(loop.operands[2]), trip_count(loop)
    if (step is None or step <= 0 or trips is not None and trips < 2
            or any(is_memref(v) for v in loop.results) or any(is_loop(o) for o in walk(loop))
            or (get_num_stages(loop) or 1) > 1
            or None in _get_counters(loop).values()):
        return [], []
    ends = []       # the last copy first
    while ops and ops[-1] in copies:
        ends.append(ops.pop())
    pairs = [copies[o] for o in ends]
    held = [view_root(v) for pair in pairs for v in pair]
    rings = []
    for k, (made, _) in enumerate(pairs):
        if not _is_made_by(made, loop):
            continue
        ring = [made]
        for source, target in pairs[k:]:    # a copy that reads a buffer stands before the one that writes it
            if source == ring[-1]:
                ring.append(target)
        if (len(ring) <= MOST and all(is_a_scratchpad_buffer(v) and v.type == made.type for v in ring)
                and all(held.count(v) == (1 if v in (ring[0], ring[-1]) else 2) for v in ring)):
            rings.append(ring[::-1])
    transfers = [o for o in walk(loop) if o.name == TransferOp.OPERATION_NAME]
    loaded = [view_root(o.opview.sram) for o in transfers if is_load(o)]
    if any(o.opview.gather_indices is not None for o in transfers) or not any(ring[-1] in loaded for ring in rings):
        return [], []
    return rings, ends


def _get_trips(rings):
    """How many trips a loop of `rings` takes a trip: with as many buffers each, all are back in their places behind them."""
    return max(map(len, rings), default=0)


def _get_counters(loop):
    """{k: the constant it moves by a trip} of the iter_args of `loop` a runtime attribute's address may rest on
    (_constant_step); None for one a cast on the way may wrap, whose two trips are not twice one."""
    return {k: _constant_step(yielded, arg, casts=()) for k, (arg, _, yielded) in enumerate(loop_like(loop).iter_args)
            if _constant_step(yielded, arg) is not None}


def _is_made_by(buffer, loop):
    """Whether each trip of `loop` has `buffer` anew: its body allocates it."""
    return is_a_scratchpad_alloc(buffer) and op_of(buffer.owner).block == loop.regions[0].blocks[0]


def _take_trips_together(loop, rings, ends, copies):
    """`loop` with _get_trips(rings) of its trips a trip, each a block of its own, and those of its `ends` that take the tiles
    round gone but for the ones after it that bring them back to their places. A ring of fewer buffers gets more of them. An
    iter_arg that counts trips (_get_counters) goes on doing so, that much faster, and is read after the loop from their
    number. What a trip makes for a coming one lives as long as the loop."""
    from mlir.dialects import arith, scf
    from mlir.ir import InsertionPoint, IntegerAttr
    lb, ub, step = list(loop.operands)[:FOR_INITS]
    n, carries = _get_trips(rings), [ring[:-1] for ring in rings]
    pairs = {pair for ring in rings for pair in zip(ring[1:], ring)}
    for ring in rings:
        allocate_in(ring[-1], loop.block)
        with InsertionPoint(op_of(ring[-1].owner)):
            ring += [op_of(ring[-1].owner).clone().results[0] for _ in range(n - len(ring))]
    body = loop.regions[0].blocks[0]
    *ops, yields = [o.operation for o in body.operations]
    ends = [o for o in ends if copies[o] in pairs]
    ops = [o for o in ops if o not in ends]
    counters = _get_counters(loop)
    others = [k for k in range(len(loop.results)) if k not in counters]

    def const(value, ty=lb.type):
        return arith.ConstantOp(ty, IntegerAttr.get(ty, value)).result

    with InsertionPoint(_outermost_after(loop, (lb, ub))):
        by, step = const_int(step), const(const_int(step))
        span = arith.MaxSIOp(arith.SubIOp(ub, lb).result, const(0)).result
        trips = arith.DivSIOp(arith.AddIOp(span, const(by - 1)).result, step).result
        left = arith.RemSIOp(trips, const(n)).result
        loop.operands[2] = const(n * by)
    for k, moves in counters.items():
        r = loop.results[k]
        if list(r.uses):
            with InsertionPoint(next_op(loop)):
                moved = arith.MulIOp(_cast(trips, r.type), const(moves, r.type)).result
                r.replace_all_uses_with(arith.AddIOp(loop.operands[FOR_INITS + k], moved).result)

    places = [{v: ring[(j + t) % n] for ring in rings for j, v in enumerate(ring)} for t in range(n)]
    for o in walk(loop):
        for v in o.operands:
            for env in places[1:]:
                _alternate_view(v, env, loop)
    arg, carried, left_by_a_trip = body.arguments[0], list(body.arguments)[FOR_ARGS:], list(yields.operands)

    def take(t, at, values):
        """The iter_args behind trip `t` of the trip and those after it, under an `if` it is one; the trip before was at `at`
        and left `values`."""
        env, at = places[t], arith.AddIOp(at, step).result
        more = arith.CmpIOp(arith.CmpIPredicate.slt, at, ub).result
        trip = scf.IfOp(more, [values[k].type for k in others], has_else=len(others) > 0)
        with InsertionPoint(trip.then_block):
            env.update(zip([arg, *carried], [at, *values]))
            for o in ops:
                _clone(o, env)
            behind = [env.get(v, v) for v in left_by_a_trip]
            if t + 1 < n:
                behind = take(t + 1, at, behind)
            scf.YieldOp([behind[k] for k in others])
        if others:
            with InsertionPoint(trip.else_block):
                scf.YieldOp([values[k] for k in others])
        results = dict(zip(others, trip.results))
        return [results.get(k, v) for k, v in enumerate(values)]

    with InsertionPoint(yields):
        for k, v in enumerate(take(1, arg, left_by_a_trip)):
            yields.operands[k] = v
        for k, moves in counters.items():
            yields.operands[k] = arith.AddIOp(carried[k], const(n * moves, carried[k].type)).result
    if _is_touched_behind(loop, sum(carries, [])):
        _bring_back(loop, rings, carries, left, ends, copies)
    for o in ends:
        o.erase()


def _bring_back(loop, rings, carries, left, ends, copies):
    """The copies behind `loop` of the tiles of `rings` into the buffers they were carried in, `carries`, for each number
    `left` of trips its last ones may be; `ends`, those of `copies` that took them round, say how one is copied."""
    from mlir.dialects import arith, scf
    from mlir.ir import InsertionPoint, IntegerAttr
    n, outer = _get_trips(rings), _get_only_reader(loop, sum(carries, []))
    how = {copies[o][1]: o for o in ends}
    with InsertionPoint(next_op(loop)):
        if outer is not None:
            _, end, by = list(outer.operands)[:FOR_INITS]
            following = arith.AddIOp(outer.regions[0].blocks[0].arguments[0], by).result
            again = arith.CmpIOp(arith.CmpIPredicate.slt, following, end).result
        for t in range(1, n):
            count = arith.ConstantOp(left.type, IntegerAttr.get(left.type, t)).result
            last = arith.CmpIOp(arith.CmpIPredicate.eq, left, count).result
            moves = scf.IfOp(last if outer is None else arith.AndIOp(last, again).result)
            with InsertionPoint(moves.then_block):
                for ring, carried in zip(rings, carries):
                    o, to = how[ring[0]], t - 1     # nothing is left in this one: each copy frees the one it reads
                    while to != n - 1:
                        source = (to + t) % n
                        if to < len(carried):
                            _clone(o, dict(zip(copies[o], (ring[source], ring[to]))))
                        to = source
                scf.YieldOp([])


def _is_touched_behind(loop, buffers):
    """Whether anything touches one of `buffers` once `loop` is done: an op behind it, the next trip of a loop around it, or
    another kernel, for a scratchpad argument."""
    if any(is_get_global(op_of(v.owner)) for v in buffers):
        return True
    left, o = list(buffers), loop
    while True:
        ops = [x.operation for x in o.block.operations]
        behind = [y for x in ops[ops.index(o) + 1:] for y in (x, *walk(x))]
        if any(is_memref(v) and view_root(v) in left for y in behind for v in y.operands):
            return True
        left = [v for v in left if op_of(v.owner).block != o.block]
        if not left:
            return False
        o = op_of(o.parent)
        if is_loop(o):
            return True


def _get_only_reader(loop, buffers):
    """The loop around `loop` whose next trip alone reads what `loop` leaves in `buffers`: they are made right outside of it,
    and nothing touches them behind `loop` in its trip or behind it. None where that is not so, as for a scratchpad argument,
    which another kernel reads."""
    outer = op_of(loop.parent)
    if outer.name != "scf.for" or any(is_memref(v) for v in outer.results):
        return None
    if any(op_of(b.owner).block != outer.block or is_get_global(op_of(b.owner)) for b in buffers):
        return None
    for o in (loop, outer):
        ops = [x.operation for x in o.block.operations]
        for x in (y for behind in ops[ops.index(o) + 1:] for y in (behind, *walk(behind))):
            if any(is_memref(v) and view_root(v) in buffers for v in x.operands):
                return None
    return outer


def _cast(v, ty):
    """Integer `v` as integer or index type `ty`."""
    from mlir.dialects import arith
    from mlir.ir import IndexType
    if v.type == ty:
        return v
    v = v if isinstance(v.type, IndexType) else arith.IndexCastOp(IndexType.get(), v).result
    return v if v.type == ty else arith.IndexCastOp(ty, v).result


def _outermost_after(loop, values):
    """`loop`, or the outermost op around it that all of `values` are made outside of: what is computed from them there
    is the same in every trip."""
    o = loop
    while op_of(o.parent).name != "func.func" and not any(_is_made_in(v, op_of(o.parent)) for v in values):
        o = op_of(o.parent)
    return o


def _is_made_in(v, op):
    from mlir.ir import BlockArgument
    return within(op_of(v.owner.owner if isinstance(v, BlockArgument) else v.owner), op)


def _alternate_view(v, env, loop):
    """In `env`, for `v` a view made outside `loop` of a buffer `env` gives another for: the same view of that one."""
    from mlir.ir import InsertionPoint
    if v in env or not is_memref(v) or view_root(v) not in env:
        return
    o = op_of(v.owner)
    if within(o, loop):
        return
    for x in o.operands:
        _alternate_view(x, env, loop)
    with InsertionPoint(loop):
        _clone(o, env)


def _clone(o, env):
    """`o` made again at the insertion point on the values `env` gives for its own, its results' added to `env`."""
    new = o.clone()
    for x in [new, *walk(new)]:
        for i, v in enumerate(x.operands):
            if v in env:
                x.operands[i] = env[v]
    env.update(zip(o.results, new.results))


def _constant_step(yielded, arg, casts=_CASTS):
    """The constant `yielded` adds to the iter_arg `arg` each trip, through `casts`, or None when it is not `arg` plus one."""
    from mlir.ir import BlockArgument
    v, step = yielded, 0
    while v != arg:
        if isinstance(v, BlockArgument):
            return None
        op = v.owner.operation
        ops = list(op.operands)
        if op.name in casts:
            v = ops[0]
        elif op.name in ("arith.addi", "arith.subi") and const_int(ops[1]) is not None:
            step += const_int(ops[1]) * (1 if op.name == "arith.addi" else -1)
            v = ops[0]
        elif op.name == "arith.addi" and const_int(ops[0]) is not None:
            step += const_int(ops[0])
            v = ops[1]
        else:
            return None
    return step
