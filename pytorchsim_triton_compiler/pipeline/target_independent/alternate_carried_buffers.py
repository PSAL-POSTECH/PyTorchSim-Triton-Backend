"""pytorchsim-alternate-carried-buffers: a loop that loads the next trip's tile into a buffer of its own and ends by copying
it into the buffer it carries takes its trips by two instead, the second, under an `if` there is one, with the two buffers
in each other's place: nothing is copied but after the loop, when an odd count left the tile in the other buffer and
something is still to read it."""

from ...dialect.pytorchsim import TransferOp, is_load, is_loop, loop_like, view_root
from ...support.bank_layout import allocate_in, fits_unshared, is_a_scratchpad_alloc, is_a_scratchpad_buffer
from ...support.ir_utils import (
    const_int, funcs, indexing_maps, is_get_global, is_memref, next_op, op_of, operand_segments, trip_count, walk, within)
from ...support.passes import pass_name
from .bufferize import FOR_ARGS, FOR_INITS

NAME = pass_name(__name__)
MARKERS = ("scf.for",)
_CASTS = ("arith.index_cast", "arith.index_castui", "arith.extsi", "arith.extui", "arith.trunci")


def run(module, **_opts):
    from mlir.ir import Location
    from mlir.passmanager import PassManager
    changed = False
    for func in funcs(module):
        # a buffer both trips use lives through both and shares its place with fewer others
        if not fits_unshared(func):
            continue
        copies = {o: tuple(o.operands) for o in walk(func.operation) if _is_copy(o)}
        for loop in [o for o in walk(func.operation) if o.name == "scf.for"]:
            pairs = _get_alternating(loop, copies)
            if pairs:
                with Location.unknown():
                    _take_trips_by_two(loop, pairs)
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


def _get_alternating(loop, copies):
    """{copy: (made, carried)} of the copies that end `loop`'s body and need not be: of one whole buffer the trip makes, which
    its body allocates, into another. Nothing touches either after its copy, so the next trip may as well read
    the first and make its own in the second. None where no such buffer is loaded (a body held twice pays for a load, which
    then runs beside the work on the tile before it), the loop holds another or carries a buffer, its step is no constant or
    its trips are fewer than two, an iter_arg counts through a cast (_get_counters), or it gathers, which the TOG can state
    under no branch in a loop (mark_runtime_attributes snapshot_of)."""
    ops = [o.operation for o in loop.regions[0].blocks[0].operations][:-1]
    step, trips = const_int(loop.operands[2]), trip_count(loop)
    if (step is None or step <= 0 or trips is not None and trips < 2
            or any(is_memref(v) for v in loop.results) or any(is_loop(o) for o in walk(loop))
            or None in _get_counters(loop).values()):
        return {}
    ends = {}
    while ops and ops[-1] in copies:
        cp = ops.pop()
        ends[cp] = copies[cp]
    held = [v for pair in ends.values() for v in pair]
    out = {cp: (made, carried) for cp, (made, carried) in ends.items()
           if all(is_a_scratchpad_buffer(v) and sum(view_root(x) == v for x in held) == 1 for v in (made, carried))
           and made.type == carried.type and _is_made_by(made, loop)}
    transfers = [o for o in walk(loop) if o.name == TransferOp.OPERATION_NAME]
    loaded = [view_root(o.opview.sram) for o in transfers if is_load(o)]
    gathers = any(o.opview.gather_indices is not None for o in transfers)
    return out if not gathers and any(made in loaded for made, _ in out.values()) else {}


def _get_counters(loop):
    """{k: the constant it moves by a trip} of the iter_args of `loop` a runtime attribute's address may rest on
    (_constant_step); None for one a cast on the way may wrap, whose two trips are not twice one."""
    return {k: _constant_step(yielded, arg, casts=()) for k, (arg, _, yielded) in enumerate(loop_like(loop).iter_args)
            if _constant_step(yielded, arg) is not None}


def _is_made_by(buffer, loop):
    """Whether each trip of `loop` has `buffer` anew: its body allocates it."""
    return is_a_scratchpad_alloc(buffer) and op_of(buffer.owner).block == loop.regions[0].blocks[0]


def _take_trips_by_two(loop, pairs):
    """`loop` with two of its trips a trip, each a block of its own, and the copies `pairs` after it under an `if`. An
    iter_arg that counts trips (_get_counters) goes on doing so, twice as fast, and is read after the loop from their number.
    What a trip makes for the next lives as long as the loop."""
    from mlir.dialects import arith, scf
    from mlir.ir import InsertionPoint, IntegerAttr
    lb, ub, step = list(loop.operands)[:FOR_INITS]
    for made, _ in pairs.values():
        allocate_in(made, loop.block)
    body = loop.regions[0].blocks[0]
    *ops, yields = [o.operation for o in body.operations]
    counters = _get_counters(loop)
    others = [k for k in range(len(loop.results)) if k not in counters]

    def const(n, ty=lb.type):
        return arith.ConstantOp(ty, IntegerAttr.get(ty, n)).result

    with InsertionPoint(_outermost_after(loop, (lb, ub))):
        n, step = const_int(step), const(const_int(step))
        span = arith.MaxSIOp(arith.SubIOp(ub, lb).result, const(0)).result
        trips = arith.DivSIOp(arith.AddIOp(span, const(n - 1)).result, step).result
        odd = arith.CmpIOp(arith.CmpIPredicate.eq, arith.RemSIOp(trips, const(2)).result, const(1)).result
        loop.operands[2] = const(2 * n)
    for k, by in counters.items():
        r = loop.results[k]
        if list(r.uses):
            with InsertionPoint(next_op(loop)):
                moved = arith.MulIOp(_cast(trips, r.type), const(by, r.type)).result
                r.replace_all_uses_with(arith.AddIOp(loop.operands[FOR_INITS + k], moved).result)

    env = {a: b for pair in pairs.values() for a, b in (pair, pair[::-1])}
    for o in walk(loop):
        for v in o.operands:
            _alternate_view(v, env, loop)
    with InsertionPoint(yields):
        env[body.arguments[0]] = arith.AddIOp(body.arguments[0], step).result
        env.update(zip(list(body.arguments)[FOR_ARGS:], list(yields.operands)))
        more = arith.CmpIOp(arith.CmpIPredicate.slt, env[body.arguments[0]], ub).result
        second = scf.IfOp(more, [loop.results[k].type for k in others], has_else=len(others) > 0)
    with InsertionPoint(second.then_block):
        for o in ops:
            if o not in pairs:
                _clone(o, env)
        scf.YieldOp([env.get(yields.operands[k], yields.operands[k]) for k in others])
    if others:
        with InsertionPoint(second.else_block):
            scf.YieldOp([yields.operands[k] for k in others])
    for k, r in zip(others, second.results):
        yields.operands[k] = r
    with InsertionPoint(yields):
        for k, by in counters.items():
            arg = body.arguments[FOR_ARGS + k]
            yields.operands[k] = arith.AddIOp(arg, const(2 * by, arg.type)).result

    outer = _get_only_reader(loop, [carried for _, carried in pairs.values()])
    with InsertionPoint(next_op(loop)):
        if outer is not None:
            _, end, by = list(outer.operands)[:FOR_INITS]
            following = arith.AddIOp(outer.regions[0].blocks[0].arguments[0], by).result
            odd = arith.AndIOp(odd, arith.CmpIOp(arith.CmpIPredicate.slt, following, end).result).result
        last = scf.IfOp(odd)
    with InsertionPoint(last.then_block):
        end = scf.YieldOp([]).operation
    for cp in ops:
        if cp in pairs:
            cp.move_before(end)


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
