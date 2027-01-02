"""pytorchsim-pipeline-loops: software pipelining of the loops that load tiles, wait and compute on them. A trip's loads
start `level` - 1 trips ahead (XLA's window buffering level) into a rotating buffer: `level` of each tile, carried by
the loop, each trip handing them on moved up by one. A loop that holds one other loop is one run of trips. `level` is
the num_stages the kernel states (get_num_stages): the copies of each tile, as an input's buffer_count in Pallas, over
the trips of the inner loop where two are one run; a kernel they do not fit is refused (_refuse_overfull). Where none is
stated it is XLA's for the loops XLA writes itself (_get_level), lowered to what fits."""
import math

from ....dialect import pytorchsim
from ....support.bank_layout import in_scratchpad, lanes_of_shape, need_per_lane
from ....support.carried_buffers import get_reaching_values
from ....support.ir_utils import (
    clone_ops, const_int, elem_bytes, funcs, get_num_stages, int_array, is_get_global, is_memref, loop_bounds, op_of,
    producer, trip_count, walk)
from ....support.matmul import KEPT_APART
from ....support.scratchpad_lives import get_life, get_slots
from ...target_independent.mark_runtime_attributes import RECORD_ID
from .lower_reduction import REDUCE_OUTPUT_BYTES

MARKERS = (pytorchsim.TransferOp.OPERATION_NAME,)

ALLOC = "memref.alloc"


def run(module, *, subtarget, **_):
    """A nest is tried first; where it is not one run of trips, its inner loop is taken alone. A loop that states its
    num_stages and loads tiles but is left as it is says so (KEPT_APART)."""
    from mlir.ir import StringAttr
    for func in funcs(module):
        loops, taken = walk(func.operation, "scf.for"), set()
        for i, loop in enumerate(loops):
            if i in taken:
                continue
            trips, stages, done = trip_count(loop) or 0, get_num_stages(loop) or 1, False
            held = [o for o in walk(loop) if o != loop and o.name in ("scf.for", "scf.while")]
            if not len(loop.results) and not held and (trips > 1 or trips and stages > 1):
                done = _pipeline_loop(func.operation, loop, subtarget)
            elif (not len(loop.results) and trips > 1 and len(held) == 1 and held[0].name == "scf.for"
                  and held[0].parent == loop):
                done = _pipeline_nest(func.operation, loop, held[0], subtarget)
                if done:
                    taken.add(i + 1)
            if not done and stages > 1 and any(_is_load(o) for o in _body(loop)):
                why = f"num_stages={stages}: no load of the loop starts trips ahead"
                loop.attributes[KEPT_APART] = StringAttr.get(why)
    return module


def _body(loop):
    return [o.operation for o in loop.regions[0].blocks[0].operations][:-1]


def _is_load(o):
    return o.name == pytorchsim.TransferOp.OPERATION_NAME and pytorchsim.is_load(o.opview)


def _touches(op):
    """(roots read, roots written) by `op` and what it holds, a wait touching nothing; None when any of it states no
    effects or touches memory it does not name. What drives a unit, or an intrinsic, and takes no buffer has none."""
    reads, writes = set(), set()
    for o in [op] + (walk(op) if len(op.regions) else []):
        if o.name in pytorchsim.WAIT_OPS:
            continue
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
            if resource or mode == "allocate":
                continue
            if v is None or mode not in ("read", "write"):
                return None
            (reads if mode == "read" else writes).add(pytorchsim.view_root(v))
    return reads, writes


def _is_pure(o):
    return not len(o.regions) and pytorchsim.effects_list(o) == []


def _get_early_loads(body, step, beside=()):
    """{load of `body`: its tile's alloc} of those that may start trips early: waited, the first to touch its tile,
    which it fills whole or writes alone, from DRAM no other op writes but in place (_is_in_place), no gather, whose
    record would stay behind. With `beside`, the ops around the loop in its outer loop, it may pass them too."""
    touched, around = [_touches(o) for o in body], [_touches(o) for o in beside]
    if None in touched or None in around:
        return {}
    waited = {const_int(o.opview.semaphore) for o in body if o.name in pytorchsim.WAIT_OPS}
    out = {}
    for i, o in enumerate(body):
        if not _is_load(o) or RECORD_ID in o.attributes or const_int(o.opview.semaphore) not in waited:
            continue
        reads, (tile,) = touched[i]
        others = around + [t for j, t in enumerate(touched)
                           if j != i and (beside or not _is_in_place(o, body[j], step))]
        if (getattr(producer(tile), "name", None) == ALLOC and not _has_its_address_taken(tile)
                and not any(reads & w for _, w in others)
                and not any(tile in r | w for r, w in touched[:i] + around)
                and (_is_whole(o, tile) or not any(tile in w for _, w in touched[i + 1:]))):
            out[o] = tile
    return out


def _is_in_place(load, store, step):
    """Whether `store` writes, trip by trip, elements only the same trip's `load` reads: one buffer at one offset, the
    loop's variable itself, neither reaching a step past it."""
    if store.name != pytorchsim.TransferOp.OPERATION_NAME or pytorchsim.is_load(store.opview):
        return False
    a, b, iv = load.opview, store.opview, load.block.arguments[0]
    if pytorchsim.view_root(a.dram) != pytorchsim.view_root(b.dram) or a.dram_offset != b.dram_offset:
        return False
    at = producer(a.dram_offset)
    if a.dram_offset != iv and (at is None or at.name != "arith.index_cast" or at.operands[0] != iv):
        return False
    return all(sum((n - 1) * s for n, s in zip(pytorchsim.moved_shape(t), int_array(t.dram_strides))) < step
               for t in (a, b))


def _is_whole(load, tile):
    """Whether `load` fills all of `tile`: nothing the trip before left in it is read."""
    from mlir.ir import MemRefType
    return math.prod(pytorchsim.moved_shape(load.opview)) == math.prod(MemRefType(tile.type).shape)


def _get_store_waits(ops, tiles):
    """The waits of `ops` on the stores of `tiles` a trip before made: those ahead of the loads that fill them again."""
    fills = [i for i, o in enumerate(ops) if _is_load(o) and pytorchsim.view_root(o.opview.sram) in tiles]
    return [o for o in ops[:min(fills, default=len(ops))] if o.name in pytorchsim.WAIT_OPS
            and any(is_memref(v) and pytorchsim.view_root(v) in tiles for v in o.operands)]


def _has_its_address_taken(tile):
    return any(op_of(u.owner).name == "memref.extract_aligned_pointer_as_index" for u in tile.uses)


def _get_backward_slice(ops, sinks, given=()):
    """`sinks` and the ops of `ops` their operands are computed by, in order, those that make the values `given` left
    out; None when one of them is not pure."""
    at = {r: o for o in ops for r in o.results}
    need, todo = set(sinks), [v for o in sinks for v in o.operands if v not in given]
    while todo:
        o = at.get(todo.pop())
        if o is None or o in need:
            continue
        if not _is_pure(o):
            return None
        need.add(o)
        todo += [v for v in o.operands if v not in given]
    return [o for o in ops if o in need]


def _estimate_vmem(loop, early):
    """The bytes, over all lanes, XLA's estimate counts for a loop fusion at level 2: two copies of each tile the loop
    loads (`early`) or stores, its reduce outputs, and one f32 accumulator of the largest loaded tile
    (EstimateFusionCost)."""
    from mlir.ir import IntegerAttr, MemRefType
    loaded = set(early)
    stored = {pytorchsim.view_root(o.opview.sram) for o in walk(loop)
              if o.name == pytorchsim.TransferOp.OPERATION_NAME and not pytorchsim.is_load(o.opview)}

    def size(tile):
        return math.prod(MemRefType(tile.type).shape)

    def held(tiles):
        return sum(size(t) * elem_bytes(MemRefType(t.type).element_type) for t in tiles)

    reduced = IntegerAttr(loop.attributes[REDUCE_OUTPUT_BYTES]).value if REDUCE_OUTPUT_BYTES in loop.attributes else 0
    return 2 * held(loaded) + 2 * held(stored) + reduced + 4 * max((size(t) for t in loaded), default=0)


def _get_level(trips, need, subtarget):
    """The trips in flight: two, or up to six where the loop is long and the scratchpad of one kernel holds them, two of
    them taking `need` bytes (XLA's GetBufferingLevelAndVmemNeededForFusion)."""
    budget = (subtarget.spad_scoped or subtarget.spad_budget) * subtarget.vector_lanes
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


def get_scratchpad_usage(func, subtarget, lives_of=None):
    """The bytes of a lane the slots `func`'s scratchpad buffers share take (get_slots, `lives_of` as there), and the
    most they may: the budget of one kernel, and what its scratchpad arguments leave."""
    from mlir.ir import FlatSymbolRefAttr
    arguments = {FlatSymbolRefAttr(o.attributes["name"]).value: o.results[0] for o in walk(func)
                 if is_get_global(o) and in_scratchpad(o.results[0].type)}
    slots = [buffers[0] for buffers in get_slots(func, lives_of)]
    held, used = (sum(_get_lane_bytes(v, subtarget) for v in vs) for vs in (arguments.values(), slots))
    return used, min(subtarget.spad_budget, subtarget.spad_size - held)


def _has_room(func, subtarget, sets, first, loop, keep):
    """Whether the scratchpad holds {tile: its copies} `sets`, each alive from `first` to the end of `loop`, beside the
    tiles themselves unless they are one of the copies (`keep`)."""
    lives = {tile: [(first, loop)] * n + ([] if keep else [get_life(tile)]) for tile, n in sets.items()}
    used, most = get_scratchpad_usage(func, subtarget, lives)
    return used <= most


def _get_lane_bytes(tile, subtarget):
    from mlir.ir import MemRefType
    ty = MemRefType(tile.type)
    return (need_per_lane(math.prod(ty.shape), lanes_of_shape(ty.shape), subtarget.vector_lanes)
            * elem_bytes(ty.element_type))


def _build_constant(ty, n):
    from mlir.dialects import arith
    from mlir.ir import IntegerAttr
    return arith.ConstantOp(ty, IntegerAttr.get(ty, n)).result


def _build_loop(ip, ty, start, trips, step, inits):
    """An scf.for at `ip` that carries `inits`, its body without a terminator."""
    from mlir.dialects import scf
    with ip:
        return scf.ForOp(*(_build_constant(ty, n) for n in (start, start + trips * step, step)), inits)


def _build_yield(loop, values):
    from mlir.dialects import scf
    from mlir.ir import InsertionPoint
    with InsertionPoint(loop.body):
        scf.YieldOp(values)


def _build_offset(ip, value, n):
    from mlir.dialects import arith
    with ip:
        return arith.AddIOp(value, _build_constant(value.type, n)).result if n else value


def _build_test(ip, predicate, value, n):
    from mlir.dialects import arith
    with ip:
        return arith.CmpIOp(arith.CmpIPredicate[predicate], value, _build_constant(value.type, n)).result


def _build_if(ip, predicate, value, n):
    """The insertion point under `if value predicate n` at `ip`."""
    from mlir.dialects import scf
    from mlir.ir import InsertionPoint
    test = _build_test(ip, predicate, value, n)
    with ip:
        branch = scf.IfOp(test)
    with InsertionPoint(branch.then_block):
        scf.YieldOp([])
    return InsertionPoint.at_block_terminator(branch.then_block)


def _build_block(ops, env, ip):
    """`ops` cloned at `ip`, reading `env`, as the body of a loop of one trip: the unit scheduler moves no op across a
    region op and places its block alone."""
    from mlir.dialects import scf
    from mlir.ir import IndexType, InsertionPoint
    if all(_is_pure(o) for o in ops):
        return
    with ip:
        zero, one = (_build_constant(IndexType.get(), n) for n in (0, 1))
        loop = scf.ForOp(zero, one, one, [])
    with InsertionPoint(loop.body):
        scf.YieldOp([])
    clone_ops(ops, dict(env), InsertionPoint.at_block_terminator(loop.body))


def _get_next_semaphore(func):
    return 1 + max(const_int(v) for o in walk(func) if o.name in pytorchsim.TRANSFER_OPS + pytorchsim.WAIT_OPS
                   for v in get_reaching_values(o.opview.semaphore))


class _RotatingBuffer:
    """What a pipelined loop's trips load the tiles of `loads` ({load: tile}) into: `count` sets of their buffers and
    semaphores (`sets`, each {what the loop's ops name: the set's}), which `loop` carries and each trip hands on moved
    up by one. Each buffer and view is made beside the tile's own, ahead of `first`, the op the first loads start
    before. The first set is the tiles themselves when `keep`; the other semaphores are numbered from `number`."""

    def __init__(self, func, loads, count, loop, keep, number, first=None):
        from mlir.ir import InsertionPoint
        inside, first = set(walk(loop)), first or loop
        behind = [o.operation for o in first.block.operations]
        behind = behind[behind.index(first):]
        for tile in loads.values():
            if op_of(tile.owner) in inside or op_of(tile.owner) in behind:
                op_of(tile.owner).move_before(first)
        semaphores = list(dict.fromkeys(o.opview.semaphore for o in loads))
        self.carried, self.views = [*loads.values(), *semaphores], []
        for tile in loads.values():
            self._add_views(tile, inside)
        self.sets = [{v: v for v in self.carried + [r for o in self.views for r in o.results]}] if keep else []
        while len(self.sets) < count:
            own = {}
            for made in [op_of(t.owner) for t in loads.values()] + self.views:
                clone_ops([made], own, InsertionPoint(made))
            with InsertionPoint.at_block_begin(func.regions[0].blocks[0]):
                own.update((v, _build_constant(v.type, number + k)) for k, v in enumerate(semaphores))
            number += len(semaphores)
            self.sets.append(own)

    def _add_views(self, value, inside):
        """Each view of `value`, and of it, that no op of `inside` makes but one reads, itself or through another view.
        One that only a trip taken out of the loop reads may start at a value computed in that trip."""
        for view in dict.fromkeys(op_of(u.owner) for u in value.uses):
            if len(view.results) == 1 and is_memref(view.results[0]) and view not in inside:
                at = len(self.views)
                self._add_views(view.results[0], inside)
                if len(self.views) > at or any(op_of(u.owner) in inside for u in view.results[0].uses):
                    self.views.insert(at, view)

    def get_inits(self):
        return [own[v] for own in self.sets for v in self.carried]

    def get_sets(self, values):
        """`values`, one of a loop for each of get_inits, as {what the loop's ops name: the set's} of each set."""
        n = len(self.carried)
        return [dict(zip(self.carried, values[i:i + n])) for i in range(0, len(values), n)]

    def get_rotated(self, values):
        n = len(self.carried)
        return values[n:] + values[:n]

    def build_views(self, own, ip):
        """`own`, a set of get_sets, with the views of its buffers made at `ip`."""
        own = dict(own)
        clone_ops(self.views, own, ip)
        return own


def _name_semaphores(ops, loads):
    """Each transfer and wait of `ops` on the semaphore of one of `loads` names it by one value."""
    named = {const_int(o.opview.semaphore): o.opview.semaphore for o in loads}
    for o in ops:
        if o.name in pytorchsim.TRANSFER_OPS + pytorchsim.WAIT_OPS and const_int(o.opview.semaphore) in named:
            o.operands[pytorchsim.operand_number(o, "semaphore")] = named[const_int(o.opview.semaphore)]


def _get_first_wait(before, tiles):
    """(the first wait after the last load of `before`, the ops ahead of a loop; whether they load into `tiles`): of the
    trip taken out ahead of the loop, whose loads the loop's first may join."""
    loads = [i for i, o in enumerate(before) if _is_load(o)]
    if not any(pytorchsim.view_root(before[i].opview.sram) in tiles for i in loads):
        return None, False
    return next((o for o in before[loads[-1]:] if o.name in pytorchsim.WAIT_OPS), None), True


def _get_last_starts(loop, after, tiles):
    """The loads into `tiles` among `after`, the ops behind `loop`, up to the first wait, with the pure ops they need:
    of the trip taken out behind the loop. They may start before the loop's last trips: nothing in between writes what
    they read or touches their tiles, and no record stays behind."""
    stop = next((i for i, o in enumerate(after) if o.name in pytorchsim.WAIT_OPS), 0)
    ops, body = after[:stop], _touches(loop)
    loads = [o for o in ops if _is_load(o) and pytorchsim.view_root(o.opview.sram) in tiles]
    for load in loads:
        near = [_touches(o) for o in ops[:ops.index(load)] if o not in loads]
        if RECORD_ID in load.attributes or body is None or None in near:
            return []
        reads, (tile,) = _touches(load)
        if any(reads & w for _, w in [body] + near) or any(tile in r | w for r, w in near):
            return []
    return (_get_backward_slice(ops, loads) or []) if loads else []


def _pipeline_loop(func, loop, subtarget):
    """`loop` with its trips' loads started level - 1 trips ahead. Where the trips taken out of it (lower-dot's first,
    fuse-elementwise-ops' last) use its tiles, they are of its run: its first loads start with the first one's, and the
    last one's with its last trips. False, nothing changed, where no load may or need start ahead."""
    from mlir.ir import InsertionPoint
    body, (start, _, step), trips = _body(loop), loop_bounds(loop), trip_count(loop)
    loads = _get_early_loads(body, step)
    tiles = list(loads.values())
    waits = _get_store_waits(body, tiles)
    starts = _get_backward_slice(body, [*waits, *loads], tiles)
    if not loads or starts is None:
        return False
    around = [o.operation for o in loop.block.operations]
    before, after = around[:around.index(loop)], around[around.index(loop) + 1:]
    first, shared = _get_first_wait(before, tiles)
    last = _get_last_starts(loop, after, tiles)
    keep = not shared and not last
    start_op, early = loop, starts
    if first is not None:
        passed = before[before.index(first):]
        touched, reads = [_touches(o) for o in passed], set().union(*(_touches(o)[0] for o in loads))
        moved = _get_backward_slice(passed + starts, starts, tiles)
        if None not in touched and moved is not None and not any(reads & w for _, w in touched):
            start_op, early = first, moved
    stages = get_num_stages(loop)
    level = (min(stages, trips + (not keep)) if stages else      # the trips taken out are of the run
             min(_get_level(trips, _estimate_vmem(loop, tiles), subtarget), trips))
    while not stages and level > 1 and not _has_room(
            func, subtarget, dict.fromkeys(tiles, level), start_op, loop, keep):
        level -= 1
    if level < 2:
        return False
    _name_semaphores(body, loads)
    allocs = [op_of(t.owner) for t in tiles]
    rest = [o for o in body if o not in loads and o not in waits and o not in allocs]
    ty, ahead, end = loop.operands[0].type, level - 1, start + trips * step
    iv = loop.regions[0].blocks[0].arguments[0]
    buffers = _RotatingBuffer(func, loads, level, loop, keep, _get_next_semaphore(func), start_op)
    ip = InsertionPoint(start_op)
    for t in range(ahead):
        with ip:
            at = _build_constant(ty, start + t * step)
        clone_ops(early, {**buffers.sets[t], iv: at}, ip)
    new = _build_loop(InsertionPoint(loop), ty, start, trips, step, buffers.get_inits())
    now, *args = new.body.arguments
    ip, sets = InsertionPoint(new.body), buffers.get_sets(args)
    then = _build_offset(ip, now, ahead * step)
    if ahead < trips:       # else the first loads are all the loop's
        where = _build_if(ip, "slt", then, end)
        clone_ops(starts, {**buffers.build_views(sets[ahead], where), iv: then}, where)
    if last:
        clone_ops(last, {}, _build_if(ip, "eq", then, end))
    _build_block(rest, {**buffers.build_views(sets[0], ip), iv: now}, ip)
    _build_yield(new, buffers.get_rotated(args))
    for o in last:
        if _is_load(o):
            o.erase()
    loop.erase()
    return True


def _get_row_values(before, later):
    """The ops of `before`, a trip's ops ahead of its inner loop, that make what `later` reads, each pure or an alloc,
    with the pure ops they need; None when one is neither."""
    made = {r: o for o in before for r in o.results}
    read = {made[v] for o in later for x in [o] + walk(o) for v in x.operands if v in made}
    if not all(_is_pure(o) or o.name == ALLOC for o in read):
        return None
    return _get_backward_slice(before, read)


def _pipeline_nest(func, outer, inner, subtarget):
    """`outer` { before; `inner` { window }; after } as one run of windows, trip k of `inner` in trip r of `outer` being
    window r * cols + k: the loads of a window start level - 1 windows ahead, whichever outer trip they are of; a tile
    loaded beside `inner` is loaded with the outer trip's first window. False, nothing changed, where it is none."""
    from mlir.ir import InsertionPoint
    rows, cols, stages = trip_count(outer), trip_count(inner), get_num_stages(inner)
    if not cols or len(inner.results) or get_num_stages(outer) not in (None, stages):
        return False
    body, window = _body(outer), _body(inner)
    before, after = body[:body.index(inner)], body[body.index(inner) + 1:]
    (lo, _, step), (k_lo, _, k_step) = loop_bounds(outer), loop_bounds(inner)
    per_window, per_row = _get_early_loads(window, k_step, before + after), _get_early_loads(body, step)
    tiles, row_tiles = list(per_window.values()), list(per_row.values())
    waits, first_waits = _get_store_waits(window, tiles), _get_store_waits(before, tiles)
    row_waits = _get_store_waits(before, row_tiles)
    window_starts = _get_backward_slice(before + window, [*waits, *per_window], tiles)
    row_starts = _get_backward_slice(before + after, [*row_waits, *per_row], row_tiles)
    first_starts = _get_backward_slice(before, first_waits, tiles)
    allocs = [op_of(t.owner) for t in tiles + row_tiles]
    before = [o for o in before if o not in allocs]
    values = _get_row_values(before, [inner] + after)
    if (not per_window or None in (window_starts, row_starts, first_starts, values)
            or any(o.block == outer.regions[0].blocks[0] and o not in first_waits
                   for t in tiles for o in (op_of(u.owner) for u in t.uses))):
        return False
    level = min(stages or _get_level(rows * cols, _estimate_vmem(outer, tiles + row_tiles), subtarget), rows * cols)
    while level > 1:
        # outer trips whose own tiles are in flight
        held = min(rows, 1 + (cols + level - 2) // cols) if per_row else 0
        sets = {**dict.fromkeys(tiles, level), **dict.fromkeys(row_tiles, held)}
        if stages or _has_room(func, subtarget, sets, outer, outer, True):
            break
        level -= 1
    else:
        return False
    _name_semaphores(window, per_window)
    _name_semaphores(before + after, per_row)
    number, ahead = _get_next_semaphore(func), level - 1
    buffers = _RotatingBuffer(func, per_window, level, outer, True, number)
    row_buffers = _RotatingBuffer(func, per_row, held, outer, True, number + level * len(per_window)) if held else None
    started = [*per_window, *per_row, *waits, *first_waits, *row_waits, *allocs]
    window_rest, before_rest, after_rest = (
        [o for o in ops if o not in started and o not in values] for ops in (window, before, after))
    iv, k_iv = (o.regions[0].blocks[0].arguments[0] for o in (outer, inner))
    end, k_end = lo + rows * step, k_lo + cols * k_step

    def start_row(row, own, row_own, ip):
        """The loads of an outer trip's own tiles, and what its first window waits for."""
        clone_ops(row_starts, {iv: row, **row_own}, ip)
        clone_ops(first_starts, {iv: row, **own}, ip)

    ip = InsertionPoint(outer)
    for t in range(ahead):
        r, k = divmod(t, cols)
        with ip:
            row, at = _build_constant(iv.type, lo + r * step), _build_constant(k_iv.type, k_lo + k * k_step)
        if k == 0:
            start_row(row, buffers.sets[t], row_buffers.sets[r] if held else {}, ip)
        clone_ops(window_starts, {**buffers.sets[t], iv: row, k_iv: at}, ip)

    inits = buffers.get_inits()
    new = _build_loop(ip, iv.type, lo, rows, step, inits + (row_buffers.get_inits() if held else []))
    row, *args = new.body.arguments
    args, row_args, here = args[:len(inits)], args[len(inits):], InsertionPoint(new.body)
    row_sets = row_buffers.get_sets(row_args) if held else [{}]
    env = {iv: row, **(row_buffers.build_views(row_sets[0], here) if held else {})}
    clone_ops(values, env, here)
    _build_block(before_rest, env, here)
    windows = _build_loop(here, k_iv.type, k_lo, cols, k_step, args)
    now, *k_args = windows.body.arguments
    turn, sets = InsertionPoint(windows.body), buffers.get_sets(k_args)
    then_row, then = _build_window_ahead(turn, row, step, now, k_end, k_step, cols, ahead)
    where = _build_if(turn, "slt", then_row, end)
    own = buffers.build_views(sets[ahead], where)
    for r in range(1, min(rows, 1 + (cols + ahead - 1) // cols)):
        k = r * cols - ahead        # the inner trip whose window ahead is the first of the outer trip r on
        if k >= 0:
            first = where if cols == 1 else _build_if(where, "eq", now, k_lo + k * k_step)
            row_own = row_buffers.build_views(row_sets[r], first) if held else {}
            start_row(_build_offset(first, row, r * step), own, row_own, first)
    clone_ops(window_starts, {**own, iv: then_row, k_iv: then}, where)
    _build_block(window_rest, {**env, **buffers.build_views(sets[0], turn), k_iv: now}, turn)
    _build_yield(windows, buffers.get_rotated(k_args))
    _build_block(after_rest, env, here)
    _build_yield(new, list(windows.results) + (row_buffers.get_rotated(row_args) if held else []))
    outer.erase()
    return True


def _build_window_ahead(ip, row, step, now, k_end, k_step, cols, ahead):
    """(outer trip, inner trip) `ahead` windows past the inner trip `now` of the outer trip `row`, at `ip`."""
    from mlir.dialects import arith
    passed, more = divmod(ahead, cols)
    row, then = _build_offset(ip, row, passed * step), _build_offset(ip, now, more * k_step)
    if not more:
        return row, then
    wraps = _build_test(ip, "sge", then, k_end)
    next_row, next_then = _build_offset(ip, row, step), _build_offset(ip, then, -cols * k_step)
    with ip:
        return arith.SelectOp(wraps, next_row, row).result, arith.SelectOp(wraps, next_then, then).result
