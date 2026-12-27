"""tpu-buffer-tiles: a loop that loads tiles, waits and computes on them keeps `level` copies of those tiles and starts
each trip's loads level - 1 trips ahead (XLA's window buffering level); a loop that holds one other loop is one run of
trips. Only loads and the pure ops they need cross from trip to trip: each trip's compute stays a block of its own."""
import math

from ....dialect import pytorchsim
from ....support.ir_utils import (
    clone_ops, const_int, funcs, int_array, is_memref, loop_bounds, op_of, producer, trip_count, walk)
from ...target_independent.mark_runtime_attributes import RECORD_ID
from .lower_distributed_reduction import REDUCE_OUTPUT_BYTES

MARKERS = (pytorchsim.TransferOp.OPERATION_NAME,)
VMEM_BYTES = 32 << 20
MAX_UNROLLED_WINDOWS = 64


def run(module, *, subtarget, **_):
    """A loop beside its first and last trips, taken out by tpu-lower-dot (_peel_k_loops), is one run of trips with them:
    the loop's first loads start with the first trip's, the last trip's while the loop's last trips compute. A nest is
    tried first; where it is not one run, its inner loop is taken alone."""
    for func in funcs(module):
        budget = subtarget.spad_scoped * subtarget.vector_lanes or VMEM_BYTES
        loops, taken = [o for o in walk(func.operation) if o.name == "scf.for"], set()
        for i, loop in enumerate(loops):
            if i in taken:
                continue
            trips = trip_count(loop)
            held = [o for o in walk(loop) if o != loop and o.name in ("scf.for", "scf.while")]
            if not trips or trips < 2 or len(loop.results):
                continue
            if not held:
                loads = _loads(_body(loop)[:-1], loop_bounds(loop)[2])
                level = _level(trips, _need(loop, loads.values()), budget)
                _buffer(func.operation, loop, trips, min(level, trips))
            elif len(held) == 1 and held[0].name == "scf.for" and held[0].parent == loop:
                if _buffer_nest(func.operation, loop, held[0], budget):
                    taken.add(i + 1)
    return module


def _body(loop):
    return [o.operation for o in loop.regions[0].blocks[0].operations]


def _is_a_buffer(v):
    return getattr(getattr(v, "owner", None), "name", None) == "memref.alloc"


def _touched(op):
    """(roots read, roots written) by `op` and what it holds; None when any of it states no effects or touches
    memory it does not name. What drives a unit, or an intrinsic, and takes no buffer touches none."""
    reads, writes = set(), set()
    for o in [op] + (walk(op) if len(op.regions) else []):
        if o.name == pytorchsim.TransferOp.OPERATION_NAME:
            tx = o.opview
            dram, tile = pytorchsim.view_root(tx.dram), pytorchsim.view_root(tx.sram)
            load = pytorchsim.is_load(tx)
            (reads if load else writes).add(dram)
            (writes if load else reads).add(tile)
            if tx.gather_indices is not None:
                reads.add(pytorchsim.view_root(tx.gather_indices))
            continue
        stated = pytorchsim.effects_list(o)
        if stated is None:
            if ((o.name.startswith("llvm.") or pytorchsim.is_target_op(o))
                    and not any(is_memref(v) for v in o.operands)):
                continue
            return None
        for mode, resource, v in stated:
            if resource:
                continue
            if v is None or mode not in ("read", "write"):
                return None
            (reads if mode == "read" else writes).add(pytorchsim.view_root(v))
    return reads, writes


def _need(loop, early):
    """The bytes, over all lanes, XLA's estimate counts for a loop fusion at level 2: two copies of each tile the loop
    loads (`early`) or stores, its reduce outputs, and one f32 accumulator of the largest loaded tile
    (EstimateFusionCost)."""
    from mlir.ir import IntegerAttr, MemRefType
    from ....support.ir_utils import elem_bytes
    loaded, stored = set(early), set()
    for o in walk(loop):
        if o.name != pytorchsim.TransferOp.OPERATION_NAME:
            continue
        tile = pytorchsim.view_root(o.opview.sram)
        if not pytorchsim.is_load(o.opview):
            stored.add(tile)

    def size(tile):
        return math.prod(MemRefType(tile.type).shape)

    def held(tiles):
        return sum(size(t) * elem_bytes(MemRefType(t.type).element_type) for t in tiles)

    reduced = IntegerAttr(loop.attributes[REDUCE_OUTPUT_BYTES]).value if REDUCE_OUTPUT_BYTES in loop.attributes else 0
    return 2 * held(loaded) + 2 * held(stored) + reduced + 4 * max((size(t) for t in loaded), default=0)


def _level(trips, need, budget):
    """The copies of a loop's loaded tiles: two, or up to six where the loop is long and `budget`, the scratchpad bytes
    of all lanes for one fusion, holds them at `need` (XLA's GetBufferingLevelAndVmemNeededForFusion)."""
    per = int(0.6 * need)
    q = budget // per if per else 0
    if q < 3:
        return 2
    n = q if (q + 0.15) * per < budget else q - 1
    top = min(n, 6)
    for i in range(4):
        if n < 3 + i:
            return 2
        if trips > 2 * (top - i):
            return top - i
    return 2


def _slots(func):
    return [const_int(o.opview.semaphore) for o in walk(func)
            if o.name in pytorchsim.TRANSFER_OPS + pytorchsim.WAIT_OPS]


def _touches(op):
    """_touched of `op`, a wait touching nothing and a loop what its body does."""
    if op.name in pytorchsim.WAIT_OPS:
        return set(), set()
    if op.name != "scf.for":
        return _touched(op)
    held = [_touches(o) for o in _body(op)[:-1]]
    return None if None in held else tuple(set().union(*(t[k] for t in held)) for k in (0, 1))


def _loads(body, step, around=None):
    """{index in `body`: tile's alloc} of the loads that may start early: waited, each its tile's one writer and first
    to touch it, from DRAM no other op writes but in place (_in_place), no gather whose record would stay behind.
    With `around`, the ops beside the loop in its outer loop, a load may pass them and earlier runs too."""
    touched, beside = [_touches(o) for o in body], [_touches(o) for o in around or ()]
    if None in touched or None in beside:
        return {}
    waited = {const_int(o.opview.semaphore) for o in body if o.name in pytorchsim.WAIT_OPS}
    out, iv = {}, body[0].block.arguments[0]
    for i, o in enumerate(body):
        if not _is_load(o) or RECORD_ID in o.attributes:
            continue
        (reads, (tile,)) = touched[i]
        others = [t for j, t in enumerate(touched)
                  if j != i and (around is not None or not _in_place(o, body[j], iv, step))] + beside
        if (_is_a_buffer(tile) and not _has_its_address_taken(tile) and const_int(o.opview.semaphore) in waited
                and not any(reads & w or tile in w for _, w in others)
                and not any(tile in r for r, _ in touched[:i] + beside)):
            out[i] = tile
    return out


def _in_place(load, store, iv, step):
    """Whether `store` writes, trip by trip, elements only the same trip's `load` reads: one buffer at one offset, the
    loop's variable itself, neither reaching a step past it."""
    if store.name != pytorchsim.TransferOp.OPERATION_NAME or pytorchsim.is_load(store.opview):
        return False
    a, b = load.opview, store.opview
    if pytorchsim.view_root(a.dram) != pytorchsim.view_root(b.dram) or a.dram_offset != b.dram_offset:
        return False
    at = producer(a.dram_offset)
    if a.dram_offset != iv and (at is None or at.name != "arith.index_cast" or at.operands[0] != iv):
        return False
    return all(sum((n - 1) * s for n, s in zip(pytorchsim.moved_shape(t), int_array(t.dram_strides))) < step
               for t in (a, b))


def _has_its_address_taken(tile):
    return any(op_of(u.owner).name == "memref.extract_aligned_pointer_as_index" for u in tile.uses)


def _slice(body, loads):
    """The indices of the pure ops of `body` the operands of `loads` are computed by; None when one is not pure."""
    at = {r: i for i, o in enumerate(body) for r in o.results}
    need, todo = set(), [v for i in loads for v in body[i].operands]
    while todo:
        i = at.get(todo.pop())
        if i is None or i in need:
            continue
        if len(body[i].regions) or pytorchsim.effects_list(body[i]) != []:
            return None
        need.add(i)
        todo += list(body[i].operands)
    return need


def _is_load(o):
    return o.name == pytorchsim.TransferOp.OPERATION_NAME and pytorchsim.is_load(o.opview)


def _hoist(op, before):
    """`op`, with the pure ops of its block its operands need, before `before`; False, nothing moved, when one is not."""
    ops = [o.operation for o in op.block.operations]
    at = {r: o for o in ops[ops.index(before):ops.index(op)] for r in o.results}
    need, todo = [], list(op.operands)
    while todo:
        o = at.get(todo.pop())
        if o is None or o in need:
            continue
        if len(o.regions) or pytorchsim.effects_list(o) != []:
            return False
        need.append(o)
        todo += list(o.operands)
    for o in sorted(need, key=ops.index) + [op]:
        o.move_before(before)
    return True


def _may_pass(load, loop, between, tiles):
    """Whether `load`, after `loop` and the ops `between`, may start before the loop's last trips: into one of `tiles`
    no op between touches, reading nothing they or the loop write, with no record to leave behind."""
    got, body, near = _touched(load), _touches(loop), [_touches(o) for o in between]
    if RECORD_ID in load.attributes or got is None or body is None or None in near:
        return False
    reads, (tile,) = got
    return (tile in tiles and not any(reads & w for _, w in [body] + near)
            and not any(tile in r | w for r, w in near))


def _clone_views(value, own, loop):
    """Each view of `value` made outside `loop`, at any depth of it, of its copy own[value], added to `own`."""
    from mlir.ir import InsertionPoint
    within = walk(loop)
    for view in {op_of(u.owner) for u in value.uses}:
        if len(view.results) != 1 or not is_memref(view.results[0]) or view in within:
            continue
        clone_ops([view], own, InsertionPoint(view))
        _clone_views(view.results[0], own, loop)


def _copies(func, loads, count, first, loop, slot):
    """`count` maps {tile: its copy, semaphore: its copy's} of `loads`, {tile: semaphore}, the first `first` empty (the
    tiles themselves), semaphores numbered from `slot`; each copy freed where its tile is."""
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint, IntegerAttr
    entry, copies = func.regions[0].blocks[0], []
    for j in range(count):
        own = {}
        for tile, sem in loads.items():
            if j < first:
                continue
            with InsertionPoint(tile.owner):
                own[tile] = tile.owner.clone().results[0]
            _clone_views(tile, own, loop)
            with InsertionPoint.at_block_begin(entry):
                own[sem] = arith.ConstantOp(sem.type, IntegerAttr.get(sem.type, slot)).result
            slot += 1
            for use in list(tile.uses):
                if op_of(use.owner).name == "memref.dealloc":
                    clone_ops([op_of(use.owner)], dict(own), InsertionPoint(op_of(use.owner)))
        copies.append(own)
    return copies


def _name_semaphores_alike(body, loads):
    """{tile: semaphore} of `loads`, each wait of `body` on one of them naming the semaphore by the transfer's value."""
    sems = {const_int(body[i].opview.semaphore): body[i].opview.semaphore for i in loads}
    for o in body:
        if o.name in pytorchsim.WAIT_OPS and const_int(o.opview.semaphore) in sems:
            o.operands[pytorchsim.operand_number(o, "semaphore")] = sems[const_int(o.opview.semaphore)]
    return {tile: body[i].opview.semaphore for i, tile in sorted(loads.items())}


def _emit_apart(ops, env, ip):
    """`ops` cloned at `ip`, reading `env`, as the body of a loop of one trip: the unit scheduler moves no op across a
    region op and places its block alone."""
    from mlir.dialects import arith, scf
    from mlir.ir import IndexType, InsertionPoint, IntegerAttr
    index = IndexType.get()
    with ip:
        zero, one = (arith.ConstantOp(index, IntegerAttr.get(index, n)).result for n in (0, 1))
        trip = scf.ForOp(zero, one, one, [])
        with InsertionPoint(trip.body):
            scf.YieldOp([])
    clone_ops(ops, env, InsertionPoint.at_block_terminator(trip.body))


def _read_later(body, at):
    """The indices of the ops of body[:at] that make what body[at:] reads, each pure; None when one is not."""
    before, used = body[:at], []
    for i, o in enumerate(before):
        for u in [op_of(u.owner) for r in o.results for u in r.uses]:
            while u.block != o.block:
                u = u.parent
            if u not in before:
                used.append(i)
    if any(len(before[i].regions) or pytorchsim.effects_list(before[i]) != [] for i in used):
        return None
    need = _slice(before, used)
    return None if need is None else need | set(used)


def _buffer_nest(func, outer, inner, budget):
    """`outer` { before; `inner` { window }; after } as one run of windows t = `inner` trips * r + k: the loads of window
    t + level - 1 start ahead of window t's compute, whichever outer trip they are of; a tile loaded beside `inner` is
    loaded once an outer trip, with the trip's first window. False, nothing changed, where that does not hold."""
    from mlir.dialects import arith, scf
    from mlir.ir import InsertionPoint, IntegerAttr
    rows, cols = trip_count(outer), trip_count(inner)
    if not cols or len(inner.results):
        return False
    body, window = _body(outer)[:-1], _body(inner)[:-1]
    at = body.index(inner)
    beside = body[:at] + body[at + 1:]
    lo, _, step = loop_bounds(outer)
    per_window = _loads(window, loop_bounds(inner)[2], around=beside)
    per_row = _loads(body, step)
    ops = body[:at] + window + body[at + 1:]
    moved = {**{at + i: t for i, t in per_window.items()},
             **{i if i < at else i + len(window) - 1: t for i, t in per_row.items()}}
    shared = _read_later(body, at)
    if not per_window or shared is None or _slice(ops, moved) is None:
        return False
    total = rows * cols
    level = min(_level(total, _need(outer, moved.values()), budget), total)
    ahead = level - 1
    row_copies = (ahead + cols + cols - 1) // cols if per_row else 1
    unrolled = math.lcm(math.lcm(level, cols) // cols, row_copies)
    if unrolled * cols > MAX_UNROLLED_WINDOWS:
        return False
    window_tiles, row_tiles = _name_semaphores_alike(window, per_window), _name_semaphores_alike(body, per_row)
    slot = max(_slots(func)) + 1
    window_copies = _copies(func, window_tiles, level, 1, outer, slot)
    row_copy = _copies(func, row_tiles, row_copies, 1, outer, slot + (level - 1) * len(window_tiles))
    window_copies[0] = {v: v for named in window_tiles.items() for v in named}

    def constant(ty, n):
        return arith.ConstantOp(ty, IntegerAttr.get(ty, n)).result

    k_lo, _, k_step = loop_bounds(inner)
    for k in range(cols):
        k_iv = inner.regions[0].blocks[0].arguments[0]
        with InsertionPoint(outer):
            now = constant(k_iv.type, k_lo + k * k_step)
        clone_ops(window, {k_iv: now}, InsertionPoint(inner))
    inner.erase()
    flat, n = _body(outer)[:-1], len(window)
    row_loads = [i if i < at else i + cols * n - 1 for i in per_row]
    window_loads = [[at + k * n + i for i in per_window] for k in range(cols)]
    early = set(sum(window_loads, row_loads))
    start = lambda loads: [flat[i] for i in sorted(_slice(flat, loads) | set(loads))]
    row_starts, starts = start(row_loads), [start(w) for w in window_loads]
    ends = [0] + [at + k * n for k in range(1, cols)] + [len(flat)]
    rest = [[flat[i] for i in range(a, b) if i not in early and i not in shared] for a, b in zip(ends, ends[1:])]
    row_values = [flat[i] for i in sorted(shared)]
    iv = outer.regions[0].blocks[0].arguments[0]
    envs = {}

    def issue(t, row, ip):
        k, env = t % cols, {iv: row, **row_copy[t // cols % row_copies]}
        if k == 0:
            clone_ops(row_starts, dict(env), ip)
        clone_ops(starts[k], {**env, **window_copies[t % level]}, ip)

    def compute(t, row, ip):
        k = t % cols
        if k == 0:
            envs.clear()
            envs.update({iv: row, **row_copy[t // cols % row_copies]})
            clone_ops(row_values, envs, ip)
        envs.update(window_copies[t % level])
        _emit_apart(rest[k], envs, ip)

    period = unrolled * cols
    runs = (total - ahead) // period
    ip = InsertionPoint(outer)
    with ip:
        fixed = lambda t: constant(iv.type, lo + t // cols * step)
        for t in range(ahead):
            issue(t, fixed(t), ip)
        if runs:
            new = scf.ForOp(constant(iv.type, lo), constant(iv.type, lo + runs * unrolled * step),
                            constant(iv.type, unrolled * step), [])
            with InsertionPoint(new.body):
                scf.YieldOp([])
            body_ip = InsertionPoint.at_block_terminator(new.body)
            with body_ip:
                row = lambda t: arith.AddIOp(new.induction_variable, constant(iv.type, t // cols * step)).result
                for t in range(period):
                    issue(t + ahead, row(t + ahead), body_ip)
                    compute(t, row(t), body_ip)
        for t in range(runs * period, total):
            if t + ahead < total:
                issue(t + ahead, fixed(t + ahead), ip)
            compute(t, fixed(t), ip)
    outer.erase()
    return True


def _buffer(func, loop, trips, buffers):
    """`loop` with `buffers` copies of its loaded tiles, unrolled by them, each trip's loads started `buffers` - 1 trips
    ahead. Where the trips beside it (tpu-lower-dot's peeled ones) use its tiles, its first loads start with the first
    trip's wait and the last trip's loads with the loop's last trips."""
    from mlir.dialects import arith, scf
    from mlir.ir import InsertionPoint, IntegerAttr
    body = _body(loop)[:-1]
    loads = _loads(body, loop_bounds(loop)[2])
    pure = _slice(body, loads) if loads else None
    if pure is None:
        return
    around = [o.operation for o in loop.block.operations]
    pos = around.index(loop)
    beside = lambda ops: any(v in loads.values() for o in ops for v in o.operands if _is_load(o))
    first = max((i for i in range(pos) if _is_load(around[i])), default=None) if beside(around[:pos]) else None
    first = next((o for o in around[first:pos] if o.name in pytorchsim.WAIT_OPS), None) if first is not None else None
    waits = next((i for i in range(pos + 1, len(around)) if around[i].name in pytorchsim.WAIT_OPS), pos)
    last = [o for i, o in enumerate(around[pos + 1:waits], pos + 1)
            if _is_load(o) and _may_pass(o, loop, around[pos + 1:i], loads.values())]
    fresh = first is not None or bool(last)
    starts = [body[i] for i in sorted(pure | set(loads))]
    rest = [o for i, o in enumerate(body) if i not in loads]
    lo, _, step = loop_bounds(loop)
    iv, ahead = loop.regions[0].blocks[0].arguments[0], buffers - 1
    copies = _copies(func, _name_semaphores_alike(body, loads), buffers, 0 if fresh else 1, loop,
                     max(_slots(func)) + 1)

    def constant(n):
        return arith.ConstantOp(iv.type, IntegerAttr.get(iv.type, n)).result

    def start(trip, at, ip):
        clone_ops(starts, {**copies[trip % buffers], iv: at}, ip)

    issued = trips - ahead
    whole = issued // buffers * buffers
    emit = clone_ops if fresh else _emit_apart

    def compute(trip, at, ip):
        emit(rest, {**copies[trip % buffers], iv: at}, ip)

    ip = InsertionPoint(loop)
    with ip:
        for t in range(ahead):
            start(t, constant(lo + t * step), ip)
        if first is not None:
            now = [o.operation for o in loop.block.operations]
            for o in [o for o in now[now.index(around[pos - 1]) + 1:now.index(loop)] if _is_load(o)]:
                _hoist(o, first)
        if whole:
            new = scf.ForOp(constant(lo), constant(lo + whole * step), constant(buffers * step), [])
            with InsertionPoint(new.body):
                scf.YieldOp([])
            inner = InsertionPoint.at_block_terminator(new.body)
            with inner:
                for j in range(buffers):
                    at = lambda k: arith.AddIOp(new.induction_variable, constant(k * step)).result
                    start(j + ahead, at(j + ahead), inner)
                    compute(j, at(j) if j else new.induction_variable, inner)
        for t in range(whole, trips):
            if t == issued:
                for o in last:
                    _hoist(o, loop)
            if t < issued:
                start(t + ahead, constant(lo + (t + ahead) * step), ip)
            compute(t, constant(lo + t * step), ip)
    loop.erase()
