"""pytorchsim-bufferize: tensor -> memref, and the repair of what that leaves behind. First an all-parallel
linalg op whose body never reads its init takes as init an input of the same type read through the same map,
so bufferize may write where it reads (one-shot-bufferize's conflict analysis decides whether it does), and what
the regions of loops and branches yield is given one tile each. Last, each buffer it allocated is checked to be a
static one of the scratchpad that nothing frees: the block that holds its memref.alloc says how long it lives."""

from ...dialect.pytorchsim import TransferOp, effects_on, operand_number, view_root
from ...support.bank_layout import SPAD_SPACE, allocate_in, in_scratchpad
from ...support.ir_utils import (
    CONDITION_VALUES, DOT_OP, DOT_OPS, FOR_ARGS, FOR_INITS, FUSED_DOT_OP, funcs, get_condition_forwarded,
    get_uses_through_views, indexing_maps, int_array, is_memref, is_view, iterator_types, view_source, name_of,
    is_unread_destination, op_of, operand_segments, parallel_iterator, producer, reads_through_this_operand,
    rename_loops, strides_and_offset, unread_destinations, walk, writes_through_this_operand)
from ...support.scratchpad_arguments import is_scratchpad_access
from ...support.scratchpad_lives import get_life

TRANSFER = "pytorchsim.transfer"

FORBIDS = ("tensor.*", "bufferization.*")

BUFFERIZE_OPTIONS = "bufferize-function-boundaries=true use-encoding-for-memory-space=true"

BUFFERIZE_PIPELINE = "builtin.module(one-shot-bufferize{" + BUFFERIZE_OPTIONS + "})"

_WIDTH_AGNOSTIC = ("arith.andi", "arith.ori", "arith.xori")

class _Fatal(Exception):
    pass


def run(module, **_opts):
    """Reuse unread inits as inputs, settle the tile of each yielded value, bufferize, repair what it leaves,
    make every buffer a scratchpad alloc at the head of its block, and refuse one that is not static or is freed."""
    from mlir.ir import Location
    from mlir.passmanager import PassManager
    PassManager.parse("builtin.module(inline)", module.context).run(module.operation)
    reuse_unread_inits(module)

    # No cse runs between this and one-shot-bufferize: it would make the generators one again.
    with Location.unknown():
        for func in funcs(module):
            for op in walk(func.operation, "scf.while"):
                _rewrite_to_forward_by_place(op)
            _rewrite_poisons_to_tiles(func)
            _rewrite_needless_copies(func)
            _rewrite_generators_per_write(func)
            _rewrite_empties_per_write(func)
            _YieldedTiles().rewrite(func)
    _apply_scratchpad_encoding(module)
    PassManager.parse(BUFFERIZE_PIPELINE, module.context).run(module.operation)

    PassManager.parse(
        "builtin.module(canonicalize,cse,canonicalize)").run(module.operation)

    with Location.unknown():
        for func in funcs(module):
            entry = func.operation.regions[0].blocks[0]
            _rewrite_copies_to_bankable_form(func, entry)
            _rewrite_i1_buffers_to_i8(func)
            _write_over_last_reads(func)
        _place_allocs_at_block_begin(module)
    PassManager.parse(
        "builtin.module(canonicalize,cse,canonicalize)").run(module.operation)
    _verify_scratchpad_allocs(module)
    return module


def reuse_unread_inits(module):
    """Every op that states its maps and iterators is read; none is recognised by name. No candidate, no
    change."""
    for func in funcs(module):
        for op in walk(func.operation):
            _rewrite_unread_inits_to_inputs(op)


def _rewrite_unread_inits_to_inputs(op):
    maps, iters = indexing_maps(op), iterator_types(op)
    if maps is None or iters is None or "operandSegmentSizes" not in op.attributes:
        return
    if any(t != parallel_iterator() for t in iters):
        return
    n_in = operand_segments(op)[0]
    if len(maps) != len(op.operands) or len(op.results) != len(op.operands) - n_in:
        return
    for slot in sorted(unread_destinations(op)):
        found = _get_candidates(op, slot, n_in, maps)
        if found:
            op.operands[slot] = found[0]


def _get_candidates(op, slot, n_in, maps):
    """The inputs that can stand as the init at `slot`, best first: one in the tile the loop around takes the result
    in for its next trip, then one nothing else uses, then operand order. An input read after `op` is not one, nor is a
    slice whose elements lie apart in the tile it is of."""
    out, carried = op.operands[slot], _get_carried_places(op.results[slot - n_in])
    inits = [op.operands[k] for k in range(n_in, len(op.operands))]
    ranked = []
    for k in range(n_in):
        v = op.operands[k]
        if v.type != out.type or maps[k] != maps[slot] or v in inits:
            continue
        if _is_slot_read(v) or _lies_apart(v) or _is_part_in_steps(v):
            continue
        others = [op_of(u.owner) for u in v.uses if op_of(u.owner) != op]
        if not _is_last_read_here(v, op, others):
            continue
        ranked.append((not any(p in _get_updated(v) for p in carried), bool(others), k))
    return [op.operands[k] for *_, k in sorted(ranked)]


def _get_carried_places(v):
    """The arguments of the body of the scf.for around `v` that hold it on the next trip."""
    ends = [(op_of(u.owner), u.operand_number) for u in v.uses if op_of(u.owner).name == "scf.yield"]
    return [end.block.arguments[1 + k] for end, k in ends if name_of(op_of(end.parent)) == "scf.for"]


def _is_slot_read(v):
    """`v` is a tile of a scratchpad argument: a view of the slot, which only the argument's stores write."""
    o = producer(v)
    return name_of(o) == TransferOp.OPERATION_NAME and is_scratchpad_access(o)


def _lies_apart(v):
    """`v` is a slice that takes one element, or every other, of each row of a tile's last axis."""
    from mlir.ir import ShapedType
    o = producer(v)
    if name_of(o) != "tensor.extract_slice":
        return False
    (size, step), row = (int_array(o.attributes[a])[-1] for a in ("static_sizes", "static_strides")), \
        ShapedType(o.operands[0].type).shape[-1]
    return step != 1 or size == 1 < row


def _is_part_in_steps(v):
    """`v` is a part of a tile that skips elements between its own in a lane, as a column of several: what is written
    there is stored in steps, and a matmul that takes it finds no run of rows."""
    o = producer(v)
    if name_of(o) != "tensor.extract_slice":
        return False
    whole, sizes = list(o.operands[0].type.shape)[1:], int_array(o.attributes["static_sizes"])[1:]
    cut = max((d for d, (n, size) in enumerate(zip(whole, sizes)) if n != size), default=0)
    return any(size != 1 for size in sizes[:cut])


def _is_last_read_here(v, op, others):
    """`v` is made in `op`'s own block and every other user sits before `op` in it: the value is
    dead once `op` has read it, on this trip and on the next."""
    from mlir.ir import BlockArgument, InsertionPoint
    block = InsertionPoint(op).block
    made_in = v.owner if isinstance(v, BlockArgument) else InsertionPoint(op_of(v.owner)).block
    if made_in != block:
        return False
    for user in others:
        while InsertionPoint(user).block != block:
            user = op_of(user.parent)
        if not user.is_before_in_block(op):
            return False
    return True


def _rewrite_poisons_to_tiles(func):
    """A tensor of no content is a new tile for each op that takes it: as a poison it has no buffer to go on in."""
    for op in [o for o in walk(func.operation, "ub.poison") if _is_tensor(o.results[0])]:
        for reader, k in [(op_of(u.owner), u.operand_number) for u in op.results[0].uses]:
            reader.operands[k] = _build_tile(op.results[0].type, reader)
        op.erase()


def _rewrite_needless_copies(func):
    """The copy of a tile an op makes is that tile, made in the place of the copy: a transfer that takes the copy may
    still read it when the next op writes where the tile was. What would write over it while something needs it takes a
    copy of its own. A loaded tile stays copied: a gather that took it as it is would start ahead of those before it,
    which wait for their copies."""
    for op in [o for o in walk(func.operation, "bufferization.alloc_tensor") if list(o.operands)]:
        made, slot = _get_first_write(op.operands[0])
        if made and made.name != TRANSFER:
            made.operands[slot] = _build_tile(made.operands[slot].type, made)
            op.results[0].replace_all_uses_with(op.operands[0])
            op.erase()


def _get_first_write(v):
    """(the op that first writes the tile `v` is made in, the slot in which it takes that tile); (None, None) where the
    tile holds something before."""
    while (op := producer(v)) is not None:
        slot, reads_init = (0, True) if op.name in _RESHAPES else _get_init(op, v.result_number)
        if slot is None or not reads_init:
            return (None, None) if slot is None else (op, slot)
        v = op.operands[slot]
    return None, None


def _rewrite_generators_per_write(func):
    """A generator -- a linalg op that reads no tensor and none of its outs and computes nothing per
    element, as a fill: it only yields scalars -- made again (with the empty tensors it writes) before
    an op that writes it in place -- a linalg op's outs, a dot's accumulator, a loop's inits -- when
    another op takes it too, or a loop between them runs the writer again. cse makes equal
    generators one value (attention's row maxes take one -inf, its dots one zero), and a loop's
    zero accumulator is hoisted out of it; one-shot-bufferize then keeps one buffer for it and gives
    every other writer, and every trip, a copy of it, which vectorize and the matmul lowering read
    from memory instead of taking the constant it is."""
    from mlir.ir import InsertionPoint
    for g in [o for o in walk(func.operation) if _is_generator(o)]:
        for res in g.results:
            uses = list(res.uses)
            writes = [(op_of(u.owner), u.operand_number) for u in uses
                      if _writes_in_place(op_of(u.owner), u)]
            again = [(o, n) for o, n in writes if _runs_again(o, g)]
            # with every use a writer and none run again, one keeps `g`
            if len(writes) == len(uses) and not again:
                writes = writes[1:]
            elif len(uses) < 2:
                writes = again
            for owner, n in writes:
                owner.operands[n] = _clone_generator(
                    g, InsertionPoint(owner)).results[res.result_number]
        if all(not list(r.uses) for r in g.results):
            g.erase()


def _rewrite_empties_per_write(func):
    """An empty tensor that several linalg ops write whole, made again beside itself for each after the first: one
    buffer for all of them would live from the first to the last, and could share its slot with none between. So is each
    load's but the first use's: two loads of a trip in one buffer could not start ahead of it (buffer-tiles)."""
    from mlir.ir import InsertionPoint
    for e in [o for o in walk(func.operation) if name_of(o) == "tensor.empty"]:
        uses = [(op_of(u.owner), u.operand_number) for u in e.results[0].uses]
        writes = [(owner, n) for owner, n in uses if n in unread_destinations(owner)]
        for owner, n in writes[1:] + [(owner, n) for owner, n in uses[1:] if owner.name == TRANSFER]:
            owner.operands[n] = e.clone(ip=InsertionPoint(e)).results[0]


def _is_generator(op):
    nm = name_of(op) or ""
    if not nm.startswith("linalg.") or not op.results:
        return False
    n_out = len(op.results)
    n_in = len(op.operands) - n_out
    if any(_is_shaped(v.type) for v in list(op.operands)[:n_in]):
        return False
    if unread_destinations(op) != set(range(n_in, len(op.operands))):
        return False
    body = op.regions[0].blocks[0]
    ops = [o.operation for o in body.operations]
    return len(ops) == 1 and all(_is_scalar_given(v, body, n_in) for v in ops[0].operands)


def _is_scalar_given(v, body, n_in):
    """`v` is one of the scalars the op takes, or a value from outside its body: the same at every
    element."""
    from mlir.ir import BlockArgument
    if isinstance(v, BlockArgument):
        return v.owner == body and v.arg_number < n_in
    return op_of(v.owner).block != body


def _is_shaped(ty):
    from mlir.ir import ShapedType
    return isinstance(ty, ShapedType)


_LOOPS = ("scf.for", "scf.while", "scf.parallel", "affine.for", "affine.parallel")


def _runs_again(o, g):
    """A loop holds `o` and not `g`: `o` runs once a trip, `g` once."""
    top = op_of(op_of(g).parent)
    p = op_of(o.parent)
    while p is not None and p != top:
        if name_of(p) in _LOOPS:
            return True
        p = op_of(p.parent) if p.parent is not None else None
    return False


def _writes_in_place(o, use):
    nm = name_of(o) or ""
    if nm == "scf.for":
        return use.operand_number >= FOR_INITS
    if nm == "scf.while":
        return True
    if nm.startswith("linalg.") or nm in DOT_OPS:
        return writes_through_this_operand(o, use)
    return False


def _clone_generator(g, ip):
    """`g` made again at `ip`, each of its outs that is an empty tensor made again with it."""
    from mlir.ir import InsertionPoint
    new = g.clone(ip=ip)
    n_in = len(new.operands) - len(new.results)
    for k in range(n_in, len(new.operands)):
        e = op_of(getattr(new.operands[k], "owner", None))
        if name_of(e) == "tensor.empty":
            new.operands[k] = e.clone(ip=InsertionPoint(new)).results[0]
    return new


class _YieldedTiles:
    """What a loop or a branch yields ends in one buffer known beforehand, because each buffer has one
    static slot: that of the tile the loop carries, or of one both arms of the branch write. First each op that
    would write over what something still needs takes a tile of its own: from there on what an op makes is in the
    buffer of the tile it takes. An op whose tile holds nothing takes a new one where a transfer moves what is made in
    that buffer: the next op to write there would wait for the transfer. Then the op that makes a yielded value makes
    it in the tile it has to end in, where nothing needs what that holds, and the rest is copied there at the end of
    the block.
    `tile_of`: the tile of each result of a branch. `placed`: (op, slot) of each op that stays in the tile it takes.
    `carried`: (its terminator, the tile of each value that yields) of each body of a loop."""

    def __init__(self):
        self.tile_of, self.placed, self.carried = {}, [], []

    def rewrite(self, func):
        writes = [(r, op, *_get_init(op, n)) for op in walk(func.operation) for n, r in enumerate(op.results)]
        writes = [(r, op, slot, reads_init) for r, op, slot, reads_init in writes if slot is not None]
        in_undefined = [(r, op, slot) for r, op, slot, _ in writes if _is_undefined(op.operands[slot])]
        for _, op, slot, reads_init in writes:
            if not _is_undefined(op.operands[slot]):
                self.rewrite_to_take_free_tile(op, slot, reads_init)
        for r, op, slot in in_undefined:
            if self.is_moved(r):
                op.operands[slot] = _build_tile(op.operands[slot].type, op)
        self.rewrite_block(func.operation.regions[0].blocks[0], [])
        for op, slot in self.placed:
            self.rewrite_to_write_where_it_reads(op, slot)
        for last, tiles in self.carried:
            _rewrite_to_yield_in_tiles(last, tiles)

    def rewrite_to_take_free_tile(self, op, slot, reads_init):
        """The tile `op` writes over in its operand `slot`: the one it takes, or one of its own, a copy where `op` reads
        it, where something still needs that: one-shot-bufferize refuses a copy into a tile still needed. So is one it
        reads in another order than its axes', as one-shot-bufferize has it."""
        tile = op.operands[slot]
        if self.may_write_over(op, slot, tile) and not (
                self.get_other_reads(op, slot, tile) and _is_turned(op, slot)):
            self.rewrite_to_write_where_it_reads(op, slot)
        else:
            op.operands[slot] = _build_tile(tile.type, op, tile if reads_init else None)

    def rewrite_block(self, block, tiles):
        """`tiles`: one for each operand of the terminator of `block` (None: it may be anywhere)."""
        last = _get_terminator(block)
        for op in [op_of(o) for o in block.operations]:
            bodies = [r.blocks[0] for r in op.regions if r.blocks]
            if op.name == "scf.if":
                own = self.build_tiles_of_arms(op, last, tiles)
                self.tile_of.update(own)
                for arm in bodies:
                    self.rewrite_block(arm, [own.get(r) for r in op.results])
            elif op.name == "scf.for":
                self.rewrite_block(bodies[0], list(bodies[0].arguments)[FOR_ARGS:])
            elif op.name == "scf.while":
                self.rewrite_block(bodies[0], [None] * CONDITION_VALUES + list(bodies[0].arguments))
                self.rewrite_block(bodies[1], list(bodies[1].arguments))
        to_copy = [k for k, _ in enumerate(tiles) if _is_tensor(last.operands[k])]
        found = True
        while found:
            found = [k for k in to_copy if self.rewrite_to_make_in(last.operands[k], tiles[k], block)]
            to_copy = [k for k in to_copy if k not in found]
        while to_copy:
            k, read_later = self.get_next_to_copy(to_copy, last, tiles)
            for v in read_later:
                held = _build_tile(v.type, last, v)
                for j in [j for j in to_copy if last.operands[j] == v]:
                    last.operands[j] = held
            last.operands[k] = _build_copy_in(last.operands[k], tiles[k], last)
            to_copy.remove(k)
        if op_of(block.owner).name in _LOOPS:
            self.carried.append((last, tiles))

    def build_tiles_of_arms(self, cond, last, tiles):
        """The tile both arms of the branch `cond` leave each of its tensor results in: the one of `tiles` the result
        goes on to, or one an arm updates or yields as it is, where that may be written over and shares no buffer with
        another result's; else a new one."""
        out, around = {}, [o.block for o in _get_holders(cond) if o.parent is not None]
        for k, res in [(k, r) for k, r in enumerate(cond.results) if _is_tensor(r)]:
            found = [t for v, t in zip(last.operands, tiles) if res in _get_updated(v)]
            found += [v for r in cond.regions for v in _get_updated(_get_terminator(r.blocks[0]).operands[k])
                      if _get_block(v) in around]
            free = [t for t in found if not self.is_needed_after(t, cond) and self.may_stay(res, t)
                    and not any(o in self.get_values_in(t, cond) for o in out.values())]
            out[res] = free[0] if free else _build_tile(res.type, cond)
        return out

    def rewrite_to_make_in(self, v, tile, block):
        """`v` is made in `tile`, from here on if not before: False where none of the ops it comes from, one after the
        other in one tile, may make it there."""
        steps, end = self.get_steps(v, tile)
        if end != tile and any(self.rewrite_to_trade_tiles(producer(made), slot, tile) for made, slot, _, _ in steps):
            steps, end = self.get_steps(v, tile)
        if end != tile:
            free = [n for n, (made, slot, reads_init, _) in enumerate(steps)
                    if self.may_make_in(made, slot, reads_init, tile, block)]
            if not free:
                return False
            steps = steps[:free[-1] + 1]
            made, slot, _, reshapes = steps[-1]
            producer(made).operands[slot] = _build_reshaped_back(tile, reshapes)
        self.placed += [(producer(made), slot) for made, slot, _, _ in steps]
        return True

    def rewrite_to_trade_tiles(self, op, slot, tile):
        """`op`, where it makes another result in the buffer of `tile`, makes that one in the tile it takes in its operand
        `slot` and the one of `slot` there, reading neither: whether it does."""
        maps, unread = indexing_maps(op), unread_destinations(op)
        if maps is None or slot not in unread or (op, slot) in self.placed:
            return False
        held = self.get_values_in(tile, op)
        for k in sorted(unread - {slot}):
            if (op.operands[k] in held and (op, k) not in self.placed and maps[k] == maps[slot]
                    and op.operands[k].type == op.operands[slot].type):
                op.operands[k], op.operands[slot] = op.operands[slot], op.operands[k]
                return True
        return False

    def may_make_in(self, made, slot, reads_init, tile, block):
        """The op of `block` that makes `made` in its operand `slot` may make it in `tile`: it reads nothing of the
        tile it takes and does not stay in that, and what `tile` holds and `made` are not needed once written over."""
        op = producer(made)
        return (op.block == block and (op, slot) not in self.placed
                and (not reads_init or _is_undefined(op.operands[slot]) and self.is_untouched(tile, op))
                and self.may_write_over(op, slot, tile) and self.may_stay(made, tile))

    def get_next_to_copy(self, to_copy, last, tiles):
        """Of the operands `to_copy` of `last`, the one whose tile the fewest others are still read from, and the
        values of those."""
        read_later = {}
        for k in to_copy:
            held = self.get_values_in(tiles[k], last)
            read_later[k] = [last.operands[j] for j in to_copy if j != k and last.operands[j] in held]
        k = min(to_copy, key=lambda k: len(read_later[k]))
        return k, read_later[k]

    def get_steps(self, v, tile):
        """Back from `v` to `tile`, or as far as an op makes a value in a tile it takes: (the value, the slot of the
        tile, whether the op reads that, the reshapes from the value to `v`) of each, and the value that ends at. A
        branch's result is in the tile its arms leave it in."""
        steps, reshapes = [], []
        while v != tile:
            op = producer(v)
            if v in self.tile_of:
                v = self.tile_of[v]
            elif name_of(op) in _RESHAPES:
                reshapes.append(op)
                v = op.operands[0]
            else:
                slot, reads_init = (None, None) if op is None else _get_init(op, v.result_number)
                if slot is None:
                    break
                steps.append((v, slot, reads_init, list(reshapes)))
                v = op.operands[slot]
        return steps, v

    def rewrite_to_write_where_it_reads(self, op, slot):
        """`op`, where it reads the tile it makes a value in, in the form in which one-shot-bufferize lets it: over the
        very value it reads, its loops in the order of the tile's axes, which makes the map the identity."""
        maps, reads = indexing_maps(op), self.get_other_reads(op, slot, op.operands[slot])
        if maps is None or not reads:
            return
        for k in [slot, *reads]:
            op.operands[k] = op.operands[reads[0]]
        if not _is_turned(op, slot):
            return
        order = _get_order(op, slot)
        rename_loops(op, [order.index(k) for k in range(len(order))])

    def may_write_over(self, op, slot, tile):
        """`op` may write what it makes in its operand `slot` over `tile`, no constant: nothing needs what that holds
        any more, and `op` takes it nowhere else, or, all its loops parallel, reads each element of it where it writes
        that element."""
        if _is_constant(tile) or self.is_needed_after(tile, op):
            return False
        others, windows, maps = self.get_other_reads(op, slot, tile), _get_windows(tile), indexing_maps(op)
        if not others or op.name == "tensor.insert_slice":
            return True
        return (maps is not None and slot < len(maps) and maps[slot].is_permutation
                and all(t == parallel_iterator() for t in iterator_types(op))
                and all(k < len(op.operands) - len(op.results) and maps[k] == maps[slot]
                        and _get_windows(op.operands[k]) == windows for k in others))

    def get_other_reads(self, op, slot, tile):
        """The slots but `slot` in which `op` takes `tile` or a value that may be in its buffer."""
        held = self.get_values_in(tile, op)
        return [k for k, v in enumerate(op.operands) if k != slot and v in held]

    def is_moved(self, v):
        """A transfer makes, or takes, `v` or a value that is in its buffer after it."""
        values = self.get_values_in(v)
        return TRANSFER in [name_of(producer(x)) for x in values] + [o.name for x in values for o, _ in _get_users(x)]

    def is_untouched(self, tile, op):
        """No op has written over `tile` when `op` begins."""
        return all(v == tile or name_of(producer(v)) in _VIEWS for v in self.get_values_in(tile, op))

    def may_stay(self, made, tile):
        """No op but the one that makes `made` writes over the buffer of `tile` before the last read of `made`."""
        op = producer(made)
        return not any(only_writes and _may_run_after(o, op, _get_block(x)) and self.is_needed_after(made, o)
                       for x in self.get_values_in(tile) for o, only_writes in _get_users(x))

    def is_needed_after(self, v, op):
        """Something may read `v`, or a value that is in its buffer when `op` begins, once it has: a window put into a
        tile is not read of that."""
        return any(not only_writes and _may_run_after(o, op, _get_block(x))
                   and not (o.name == "tensor.insert_slice"
                            and _get_windows(v) == [_get_window(o, 1), *_get_windows(x)])
                   for x in self.get_values_in(v, op) for o, only_writes in _get_users(x))

    def get_values_in(self, tile, op=None):
        """`tile` and the values that are in its buffer when `op` begins (None: at any time): the tile an op takes and
        what it makes in it, a branch's result and its tile, and every view of these, whenever it is taken."""
        holders, out, todo = _get_holders(op), [], [tile]
        while todo:
            x = todo.pop()
            if x in out or x != tile and _is_undefined(x):
                continue
            out.append(x)
            if x in self.tile_of:
                todo.append(self.tile_of[x])
            elif producer(x) is not None:
                back = _get_tied_operand(x)
                if back is not None:
                    todo.append(back)
            made = [r for u in x.uses for r in _get_tied_results(op_of(u.owner), u.operand_number)]
            made += [r for r, t in self.tile_of.items() if t == x]
            todo += [r for r in made if producer(r) not in holders and (
                op is None or producer(r).name in _VIEWS or _may_run_after(op, producer(r), _get_block(x)))]
        return out


def _rewrite_to_forward_by_place(loop):
    """The while `loop`, its condition forwarding each value at the place it takes it, as one-shot-bufferize asks: a
    value only the condition reads is not among what the condition of a canonical while forwards. A tile the condition
    makes gets a place of its own."""
    from mlir.ir import InsertionPoint, Location, Operation
    before, after = [r.blocks[0] for r in loop.regions]
    last, carried, forwarded = _get_terminator(before), list(before.arguments), get_condition_forwarded(loop)
    made = [v for v in forwarded if v not in carried]
    tiles = [v for v in made if _is_tensor(v)]
    values = [*carried, *tiles, *(v for v in made if v not in tiles)]
    args = [after.add_argument(v.type, Location.unknown()) for v in values]
    for v in tiles:
        before.add_argument(v.type, Location.unknown())
    with InsertionPoint(last):
        Operation.create("scf.condition", operands=[last.operands[0], *values])
    last.erase()
    last = _get_terminator(after)
    with InsertionPoint(last):
        Operation.create("scf.yield", operands=[*last.operands, *args[len(carried):len(carried) + len(tiles)]])
    last.erase()
    inits = [*loop.operands, *(_build_tile(v.type, loop) for v in tiles)]
    with InsertionPoint(loop):
        new = Operation.create("scf.while", results=[v.type for v in values], operands=inits, regions=2)
    for v, arg, res in zip(forwarded, list(after.arguments), loop.results):
        arg.replace_all_uses_with(args[values.index(v)])
        res.replace_all_uses_with(new.results[values.index(v)])
    for _ in forwarded:
        after.erase_argument(0)
    before.append_to(new.regions[0])
    after.append_to(new.regions[1])
    loop.erase()


def _build_tile(ty, before, copied=None):
    """A new tile, which holds what `copied` does, or nothing."""
    from mlir.dialects import bufferization
    from mlir.ir import InsertionPoint
    with InsertionPoint(before):
        tile = bufferization.AllocTensorOp(ty, []).result
    return tile if copied is None else _build_copy_in(copied, tile, before)


def _build_copy_in(v, tile, before):
    """`v` copied into `tile`."""
    from mlir.ir import InsertionPoint, Operation
    with InsertionPoint(before):
        return Operation.create("bufferization.materialize_in_destination", results=[v.type],
                                operands=[v, tile]).results[0]


def _rewrite_to_yield_in_tiles(last, tiles):
    """What the terminator `last` of a loop's body yields, where that is in its tile, as a copy into that very tile, one
    canonicalize drops: the type of its buffer is then that of the tile. One-shot-bufferize would look for it back from
    the value, in both arms of each branch, and so twice as long with each. It refuses such a copy where it cannot tell
    from the first that the two are one buffer."""
    for k, tile in enumerate(tiles):
        v = last.operands[k]
        if _is_tensor(v) and v != tile and tile in _get_updated(v, known=True):
            last.operands[k] = _build_copy_in(v, tile, last)


def _build_reshaped_back(tile, reshapes):
    """`tile` in the shape from which `reshapes`, last first, make it: right behind where `tile` is made, since
    one-shot-bufferize takes a reshape for an op that reads."""
    from mlir.ir import DenseI64ArrayAttr, InsertionPoint, Operation, RankedTensorType
    for o in reshapes:
        was = RankedTensorType(o.operands[0].type)
        attrs = {"reassociation": o.attributes["reassociation"]}
        if o.name == "tensor.collapse_shape":
            attrs["static_output_shape"] = DenseI64ArrayAttr.get(list(was.shape))
        made = producer(tile)
        with InsertionPoint.at_block_begin(tile.owner) if made is None else InsertionPoint.after(made):
            tile = Operation.create(_RESHAPES[o.name], results=[was], operands=[tile], attributes=attrs).results[0]
    return tile


_RESHAPES = {"tensor.expand_shape": "tensor.collapse_shape", "tensor.collapse_shape": "tensor.expand_shape"}
_VIEWS = (*_RESHAPES, "tensor.extract_slice", "tensor.cast")
_UNDEFINED = ("tensor.empty", "bufferization.alloc_tensor")


def _is_undefined(v):
    """`v` is a tile of no content: nothing is lost where another stands for it."""
    while name_of(producer(v)) in _RESHAPES:
        v = producer(v).operands[0]
    op = producer(v)
    return name_of(op) in _UNDEFINED and not list(op.operands)


def _is_constant(v):
    return name_of(producer(v)) == "arith.constant"


def _get_init(op, n):
    """(the slot of the operand `op` makes its result `n` in, whether it reads what that holds); (None, None) where it
    makes the result anew."""
    slot = _get_init_slot(op, n)
    return (slot, _reads_init(op, slot)) if slot is not None else (None, None)


def _get_init_slot(op, n):
    """_get_init's slot."""
    got = _get_first_slot(op) if _is_tensor(op.results[n]) else None
    return None if got is None else got[0] + n * got[1]


def _get_first_slot(op):
    """(the slot in which `op` makes its first result, the slots from there to the next result's); None where it makes
    its results anew."""
    nm = op.name
    if nm.startswith("linalg."):
        return len(op.operands) - len(op.results), 1
    return {"scf.for": (FOR_INITS, 1), "scf.while": (0, 1), DOT_OP: (2, 0), FUSED_DOT_OP: (2, 1),
            "pytorchsim.transfer": (2, 0), "pytorchsim.gather": (2, 0), "pytorchsim.convert_layout": (1, 0),
            "tensor.insert_slice": (1, 0), "bufferization.materialize_in_destination": (1, 0)}.get(nm)


def _reads_init(op, slot):
    """Whether `op` reads what its operand `slot`, which it makes a result in, holds."""
    nm = op.name
    if nm.startswith("linalg."):
        return not is_unread_destination(op, slot)
    if nm == FUSED_DOT_OP:
        return slot == 2
    if nm in ("pytorchsim.transfer", "pytorchsim.convert_layout"):
        return ("subview" if nm == "pytorchsim.transfer" else "into_window") in op.attributes
    return nm not in ("pytorchsim.gather", "bufferization.materialize_in_destination")


def _get_order(op, slot):
    """The loop of `op` along each axis of its operand `slot`; none where the op is no loop."""
    from mlir.ir import AffineDimExpr
    maps = indexing_maps(op)
    return [] if maps is None else [AffineDimExpr(e).position for e in maps[slot].results]


def _is_turned(op, slot):
    """The loops of `op` are in another order than the axes of its operand `slot`."""
    order = _get_order(op, slot)
    return order != sorted(order)


def _get_window(op, slot):
    """What tells the window the slice op `op` takes out of its operand `slot`, or puts in there, from any other."""
    return [*(op.attributes[k] for k in ("static_offsets", "static_sizes", "static_strides")),
            *list(op.operands)[slot + 1:]]


def _get_windows(v):
    """The windows of its buffer `v` is cut out of, the last cut first."""
    out, op = [], producer(v)
    while op is not None:
        if op.name == "tensor.extract_slice":
            out.append(_get_window(op, 0))
        back = _get_tied_operand(v)
        if back is None:
            break
        v, op = back, producer(back)
    return out


def _get_updated(v, known=False):
    """`v` and, back from it, each value the ops that make it update in place, in either arm of a branch. `known`: each
    they write over, read or not, as far as one-shot-bufferize can tell from the first: not through a loop."""
    out, todo = [], [v]
    while todo:
        x = todo.pop(0)
        if x in out:
            continue
        out.append(x)
        o = producer(x)
        if name_of(o) == "scf.if":
            todo += [_get_terminator(r.blocks[0]).operands[x.result_number] for r in o.regions]
        elif o is not None:
            slot, reads_init = _get_init(o, x.result_number)
            goes_on = slot is not None and o.name not in _LOOPS if known else reads_init
            todo += [o.operands[slot]] if goes_on else []
    return out


def _get_users(v):
    """(op, whether it only writes over `v`) for each use of `v` but a view of it."""
    out = []
    for u in v.uses:
        op = op_of(u.owner)
        if op.name not in _VIEWS:
            slot = u.operand_number
            out.append((op, bool(_get_tied_results(op, slot)) and not _reads_init(op, slot)))
    return out


def _may_run_after(user, op, home):
    """`user`, which takes a value the block `home` makes, may run once `op` has begun: a loop runs both again with the
    same value, or `user` is another op and stands after `op` in the innermost block that holds both."""
    holders, itself = _get_holders(op), user == op
    blocks = [h.block for h in holders if h.parent is not None]
    while user.block not in blocks:
        user = op_of(user.parent)
    k = blocks.index(user.block)
    if home in blocks and any(h.name in _LOOPS for h in holders[k + 1:blocks.index(home) + 1]):
        return True
    ours = holders[k]
    return not itself and (ours.name in _LOOPS if ours == user else ours.is_before_in_block(user))


def _get_tied_operand(v):
    """The operand of the op that makes `v` whose buffer `v` is in, or may be; None where there is none."""
    op = producer(v)
    if op.name in _VIEWS:
        return op.operands[0]
    slot = _get_init_slot(op, v.result_number)
    return None if slot is None else op.operands[slot]


def _get_tied_results(op, slot):
    """The results of `op` that are in the buffer of its operand `slot`, or may be."""
    if op.name in _VIEWS:
        return [op.results[0]] if slot == 0 else []
    got = _get_first_slot(op)
    if got is None:
        return []
    (first, step), results = got, op.results
    if step:
        at = [slot - first] if 0 <= slot - first < len(results) else []
    else:
        at = range(len(results)) if slot == first else []
    return [results[n] for n in at if _is_tensor(results[n])]


def _get_holders(op):
    """`op` and each op that holds it, inside out."""
    out = []
    while op is not None:
        out.append(op)
        op = op_of(op.parent)
    return out


def _get_block(v):
    from mlir.ir import BlockArgument
    return v.owner if isinstance(v, BlockArgument) else op_of(v.owner).block


def _is_tensor(v):
    from mlir.ir import RankedTensorType
    return isinstance(v.type, RankedTensorType)


def _rewrite_copies_to_bankable_form(func, entry):
    """Each copy written as a linalg.generic, but that of a tile which is loaded in place instead."""
    _rewrite_joins_to_load_in_place(func, entry)
    _rewrite_subview_copies_to_read_in_place(func, entry)
    for cp, src, dst in _get_copies(func):
        _rewrite_copy_to_linalg_generic(cp, src, dst)


def _rewrite_joins_to_load_in_place(func, entry):
    """A tile only loads, fills and copies write, copied whole into a window that is one run of each lane of a buffer
    only such ops write (a join, or a join of joins): each writer made to write that window's part, a bank view, and
    the copy gone."""
    from ...dialect.pytorchsim import is_load
    from ...support.bank_layout import bank_cast, is_a_scratchpad_buffer, row_major
    from mlir.ir import MemRefType

    def writes(buffer, copies):
        """{(op, operand): its (first, past the last) element in a lane} of `buffer`'s writers, the ops of `copies` that
        read it left out; None when one is not at the top of the body, no such op, or writes no one run."""
        out = {}
        for u in get_uses_through_views(buffer):
            o, k = op_of(u.owner), u.operand_number
            if not writes_through_this_operand(o, u):
                continue
            known = o in copies or o.name == "linalg.fill" or o.name == TRANSFER and is_load(o)
            run = _run_per_lane(o.operands[k]) if known and _get_index(ops, o) is not None else None
            if run is None:
                return None
            out[o, k] = run
        return out

    for cp, src, dst in _get_copies(func):
        ops, copies = [o.operation for o in entry.operations], [c[0] for c in _get_copies(func)]
        tile, join = view_root(src), view_root(dst)
        if tile == join or not all(is_a_scratchpad_buffer(v) and _get_index(ops, op_of(v.owner)) is not None
                                   for v in (tile, join)):
            continue
        into, parts = writes(join, copies), writes(tile, copies)
        at = _get_index(ops, cp)
        if into is None or parts is None or at is None or _run_per_lane(src) is None:
            continue
        ends = sorted(into.values())
        first, last = next(r for (o, _), r in into.items() if o == cp)
        if any(a[1] > b[0] for a, b in zip(ends, ends[1:])) or _run_per_lane(src) != (0, last - first):
            continue
        uses = [(op_of(u.owner), u.operand_number) for u in get_uses_through_views(tile)]
        if any(o != cp and ((o, k) not in parts or _get_index(ops, o) > at) for o, k in uses):
            continue
        if _get_index(ops, op_of(tile.owner)) < _get_index(ops, op_of(join.owner)):
            op_of(join.owner).move_before(op_of(tile.owner))
        for (o, k), run in parts.items():
            shape = list(MemRefType(o.operands[k].type).shape)
            o.operands[k] = bank_cast(join, first + run[0], shape, row_major(shape))
        cp.erase()


def _rewrite_subview_copies_to_read_in_place(func, entry):
    """A buffer one copy fills, whole, with one run of each lane of a tile that nothing writes there while the copied
    values are read (a cut one-shot-bufferize copies to regroup its axes): each reader made to read the tile's run, a
    bank view, and the copy gone. An op may take the buffer for its own values: what reads it later reads those. A
    gather's indices stay copied, though a transfer could read them in the tile."""
    from ...support.bank_layout import bank_cast, is_a_scratchpad_buffer, row_major
    from mlir.ir import MemRefType

    for cp, *_ in _get_copies(func):
        src, dst = cp.operands          # a copy before may have been of what this one copies
        ops = [o.operation for o in entry.operations]
        tile, cut, at = view_root(src), view_root(dst), _get_index(ops, cp)
        if at is None or tile == cut or not all(is_a_scratchpad_buffer(v) for v in (tile, cut)):
            continue
        run, filled = _run_per_lane(src), _run_per_lane(dst)
        if run is None or filled != (0, run[1] - run[0]) or filled != _run_per_lane(cut):
            continue
        uses = [(op_of(u.owner), u) for u in get_uses_through_views(cut) if op_of(u.owner) != cp]
        writes = [(_get_index(ops, o), k) for k, (o, u) in enumerate(uses) if writes_through_this_operand(o, u)]
        if writes:
            # the first to write the buffer writes all of it and reads none of it there: the copy's readers end with it
            if any(i is None for i, _ in writes):
                continue
            first, k = min(writes)
            o, u = uses[k]
            if (o.name != "linalg.generic" or not indexing_maps(o)[u.operand_number].is_permutation
                    or reads_through_this_operand(o, u) or _run_per_lane(o.operands[u.operand_number]) != filled):
                continue
            uses = [(o, u) for o, u in uses if not writes_through_this_operand(o, u)
                    and (_get_top_index(ops, o) is None or _get_top_index(ops, o) <= first)]
        if any("read" not in effects_on(o, o.operands[u.operand_number]) or _is_gather_index(o, u.operand_number)
               for o, u in uses):
            continue
        reads = [(o, u.operand_number) for o, u in uses]
        parts = [_run_per_lane(o.operands[k]) for o, k in reads]
        until = [_get_top_index(ops, o) for o, _ in reads]
        if (not reads or None in parts or None in until or min(until) < at
                or any(MemRefType(o.operands[k].type).element_type != MemRefType(tile.type).element_type
                       for o, k in reads)):
            continue

        def spoils(u):
            o = op_of(u.owner)
            place = _get_top_index(ops, o)
            if not writes_through_this_operand(o, u) or place is not None and not at < place <= max(until):
                return False
            there = _run_per_lane(o.operands[u.operand_number])
            return there is None or there[0] < run[1] and run[0] < there[1]

        if any(spoils(u) for u in get_uses_through_views(tile)):
            continue
        for (o, k), part in zip(reads, parts):
            shape, first = list(MemRefType(o.operands[k].type).shape), run[0] + part[0]
            whole = first == 0 and shape == list(MemRefType(tile.type).shape)
            o.operands[k] = tile if whole else bank_cast(tile, first, shape, row_major(shape))
        cp.erase()


def _is_gather_index(o, k):
    """Whether operand `k` of `o` is the tile of indices a transfer gathers or scatters by."""
    return o.name == TRANSFER and o.opview.gather_indices is not None and k == operand_number(o, "gather_indices")


def _run_per_lane(v):
    """(first, past the last) element a lane holds of the scratchpad view `v`, when they are one run in the
    order of `v`'s axes, its lane axis whole; None when they are not, or start at a place known at run time."""
    from mlir.ir import MemRefType, ShapedType
    from ...support.bank_layout import bank_layout
    from ...contract import machine
    if (strides_and_offset(v) or (None, 0))[1] == ShapedType.get_dynamic_stride_or_offset():
        return None
    shape = list(MemRefType(v.type).shape)
    root = list(MemRefType(view_root(v).type).shape)
    strides, offset = bank_layout(v)
    lanes = machine.VECTORLANE_SIZE
    if len(shape) < 2 or shape[0] % lanes or root[0] % lanes:
        return None
    run = 1
    for n, k in reversed(list(zip(shape[1:], strides[1:]))):
        if n != 1 and k != run:
            return None
        run *= n
    if shape[0] > lanes and strides[0] != run:
        return None
    return offset, offset + run * (shape[0] // lanes)


def _get_copies(func):
    return [(o, *o.operands) for o in walk(func.operation) if o.name == "memref.copy"]


def _get_index(ops, target):
    for i, o in enumerate(ops):
        if o == target:
            return i
    return None


def _get_top_index(ops, target):
    """Where in `ops` `target` is, or the one of them that holds it."""
    return next((i for i in (_get_index(ops, o) for o in _get_holders(target)) if i is not None), None)


def _rewrite_copy_to_linalg_generic(cp, src, dst):
    from mlir.ir import InsertionPoint
    roots = (_get_storage_root(src), _get_storage_root(dst))
    if roots == ("func.arg", "func.arg"):
        return
    if roots != ("memref.alloc", "memref.alloc"):
        raise _Fatal(
            f"memref.copy between storage this pass cannot place "
            f"({roots[0]} and {roots[1]}): it is neither DRAM to DRAM nor "
            f"between two allocs this pass will bank, so whether it walks a "
            f"lane-banked buffer contiguously cannot be decided: {cp}")
    with InsertionPoint(cp):
        _build_copy_into(src, dst)
    cp.erase()


def _get_storage_root(v):
    """What makes the buffer `v` is a view of: an op, by name, or the region it is an argument of."""
    v = view_root(v)
    if producer(v) is not None:
        return producer(v).name
    host = op_of(v.owner.owner).name
    return "func.arg" if host == "func.func" else f"{host} block argument"


def _get_terminator(block):
    ops = block.operations
    return ops[len(ops) - 1].operation


def _rewrite_i1_buffers_to_i8(func):
    from mlir.ir import IntegerType

    i1 = IntegerType.get_signless(1)
    i8 = IntegerType.get_signless(8)

    for op in list(walk(func.operation)):
        if op.name == "memref.alloc" and _get_memref_elem(op.results[0]) == i1:
            _apply_i8_elem_type(op.results[0], i8)
    _apply_i8_to_every_view(func, i1, i8)
    _rewrite_i1_edges_to_i8(func, i1, i8)
    _rewrite_trunc_ext_chain_to_i8(func, i1, i8)


def _get_memref_elem(v):
    from mlir.ir import MemRefType
    try:
        return MemRefType(v.type).element_type
    except (ValueError, TypeError):
        return None


def _apply_i8_elem_type(v, i8):
    from mlir.ir import MemRefType
    ty = MemRefType(v.type)
    v.set_type(MemRefType.get(ty.shape, i8, ty.layout, ty.memory_space))


def _apply_i8_to_every_view(func, i1, i8):
    for op in walk(func.operation):
        src = view_source(op)
        if src is not None and _get_memref_elem(src) == i8 and _get_memref_elem(op.results[0]) == i1:
            _apply_i8_elem_type(op.results[0], i8)


def _rewrite_i1_edges_to_i8(func, i1, i8):
    from mlir.ir import InsertionPoint, Operation
    from mlir.dialects import arith
    for op in list(walk(func.operation)):
        if (op.name == "memref.load"
                and _get_memref_elem(op.operands[0]) == i8
                and op.results[0].type == i1):
            res = op.results[0]
            readers = [(u.owner, u.operand_number) for u in res.uses]
            res.set_type(i8)
            with InsertionPoint(op.operation):
                narrow = arith.TruncIOp(i1, res)
            narrow.operation.move_after(op.operation)
            for owner, idx in readers:
                owner.operands[idx] = narrow.result
            continue
        if (op.name == "linalg.fill" and len(op.operands) == 2
                and _get_memref_elem(op.operands[1]) == i8
                and op.operands[0].type == i1):
            with InsertionPoint(op), op.location:
                wide = Operation.create("arith.extui", results=[i8],
                                        operands=[op.operands[0]])
            op.operands[0] = wide.results[0]
            blk = op.regions[0].blocks[0]
            if len(blk.arguments) and blk.arguments[0].type == i1:
                blk.arguments[0].set_type(i8)
        edges = _get_body_edges(op)
        if edges is None:
            continue
        block, taken, yield_op, outs = edges
        for arg, buffer in taken:
            if _get_memref_elem(buffer) != i8 or arg.type != i1:
                continue
            arg.set_type(i8)
            with InsertionPoint.at_block_begin(block), op.location:
                narrow = Operation.create("arith.trunci", results=[i1],
                                          operands=[arg])
            arg.replace_all_uses_with(narrow.results[0])
            narrow.operands[0] = arg
        for j in range(len(yield_op.operands)):
            if (_get_memref_elem(outs[j]) == i8
                    and yield_op.operands[j].type == i1):
                with InsertionPoint(yield_op), yield_op.location:
                    wide = Operation.create("arith.extui", results=[i8],
                                            operands=[yield_op.operands[j]])
                yield_op.operands[j] = wide.results[0]


def _get_body_edges(op):
    """(the body of a linalg op or a fused dot, [(argument, the buffer it is an element of)], its yield, the buffers
    that gets the elements of); None for another op."""
    if not (op.name.startswith("linalg.") or op.name == FUSED_DOT_OP) or not op.regions:
        return None
    block, operands = op.regions[0].blocks[0], list(op.operands)
    yield_op = block.operations[len(block.operations) - 1]
    outs = operands[len(operands) - len(yield_op.operands):]
    if op.name == FUSED_DOT_OP:
        n_out, n_in = operand_segments(op)[3:5]
        outs = operands[3:3 + n_out]
        operands = [operands[2], *operands[3 + n_out:3 + n_out + n_in], *outs]
    elif yield_op.name != "linalg.yield" or len(block.arguments) != len(operands):
        return None
    return block, list(zip(block.arguments, operands)), yield_op, outs


def _rewrite_trunc_ext_chain_to_i8(func, i1, i8):
    from mlir.ir import InsertionPoint, Operation
    # Picked before the first rewrite: it erases ops of a body, which walk gives too.
    for op in [o for o in walk(func.operation) if o.name.startswith("linalg.") and o.regions]:
        block = op.regions[0].blocks[0]
        for ext in [o for o in list(block.operations)
                    if name_of(o) == "arith.extui"]:
            if ext.results[0].type != i8 or ext.operands[0].type != i1:
                continue
            comb = op_of(getattr(ext.operands[0], "owner", None))
            if comb is None or name_of(comb) not in _WIDTH_AGNOSTIC:
                continue
            if len(list(comb.results[0].uses)) != 1:
                continue
            srcs = [_get_truncated_source(x, i1, i8) for x in comb.operands]
            if any(s is None for s in srcs):
                continue
            with InsertionPoint(comb), comb.location:
                wide = Operation.create(name_of(comb), results=[i8],
                                        operands=srcs)
            ext.results[0].replace_all_uses_with(wide.results[0])
            ext.erase()
            dead = [comb] + [op_of(x.owner) for x in comb.operands]
            comb.erase()
            for d in dead[1:]:
                if not len(list(d.results[0].uses)):
                    d.erase()


def _get_truncated_source(v, i1, i8):
    o = op_of(getattr(v, "owner", None))
    if o is None or name_of(o) != "arith.trunci":
        return None
    src = o.operands[0]
    return src if src.type == i8 and v.type == i1 else None


def _apply_scratchpad_encoding(module):
    """Every tensor but a constant typed with the scratchpad's space as its encoding, which one-shot-bufferize
    gives each buffer it makes (use-encoding-for-memory-space); a constant stays a global."""
    from mlir.dialects import arith
    from mlir.ir import FunctionType, IntegerAttr, IntegerType, RankedTensorType, TypeAttr
    space = IntegerAttr.get(IntegerType.get_signless(64), SPAD_SPACE)

    def encoded(ty):
        try:
            t = RankedTensorType(ty)
        except ValueError:
            return ty
        return t if t.encoding is not None else RankedTensorType.get(list(t.shape), t.element_type, space)
    for op in walk(module.operation):
        for block in (b for r in op.regions for b in r.blocks):
            for a in block.arguments:
                a.set_type(encoded(a.type))
        if not isinstance(op.opview, arith.ConstantOp):
            for r in op.results:
                r.set_type(encoded(r.type))
    for func in funcs(module):
        ft = FunctionType(TypeAttr(func.operation.attributes["function_type"]).value)
        func.operation.attributes["function_type"] = TypeAttr.get(
            FunctionType.get([encoded(t) for t in ft.inputs], [encoded(t) for t in ft.results]))


def _write_over_last_reads(func):
    """A buffer first touched by a linalg op that folds too, which writes an element of it an iteration, is the buffer
    whose life ends as the op reads the same element of it: one-shot-bufferize writes over an input only where every
    loop is parallel."""
    for op in [o for o in walk(func.operation) if (name_of(o) or "").startswith("linalg.")]:
        maps, iters = indexing_maps(op), iterator_types(op)
        if maps is None or all(t == parallel_iterator() for t in iters):
            continue
        n_in, held = operand_segments(op)[0], op.regions[0].blocks[0].arguments
        for slot in range(n_in, len(op.operands)):
            out = op.operands[slot]
            if list(held[slot].uses) or not maps[slot].is_permutation or not _lives_from_or_to(out, op, 0):
                continue
            over = next((v for v, m in zip(list(op.operands)[:n_in], maps)
                         if v.type == out.type and m == maps[slot] and _lives_from_or_to(view_root(v), op, 1)), None)
            if over is not None:
                alloc = op_of(out.owner)
                out.replace_all_uses_with(over)
                alloc.erase()


def _lives_from_or_to(buffer, op, end):
    """`buffer` is one allocated in `op`'s block that `op` is the first (`end` 0) or the last (1) to touch."""
    if name_of(producer(buffer)) != "memref.alloc" or op_of(buffer.owner).block != op.block:
        return False
    life = get_life(buffer)
    return life is not None and life[end] == op


def _place_allocs_at_block_begin(module):
    """Every buffer bufferize allocated at the head of the block it allocated it in, each one moved ahead of the last: a
    trip of a loop has its own. Every alias of one is a view."""
    for func in funcs(module):
        for op in _get_allocs(func):
            if len(op.operands):
                raise _Fatal(f"dynamically sized alloc cannot be scratchpad: {op}")
            allocate_in(op.results[0], op.block)
            _verify_aliases_are_views(op.results[0])


def _get_allocs(func):
    """Each op of `func` stating it allocates a memref (its effects, not its name)."""
    return [o for o in walk(func.operation)
            if any(is_memref(r) and "allocate" in effects_on(o, r) for r in o.results)]


def _verify_scratchpad_allocs(module):
    """Every buffer allocated is one of the scratchpad, of static shape, that no op frees: its block's end ends its
    life."""
    from mlir.ir import MemRefType, ShapedType
    for func in funcs(module):
        for op in _get_allocs(func):
            v = op.results[0]
            freed = [op_of(u.owner) for u in v.uses if "free" in effects_on(op_of(u.owner), v)]
            if freed:
                raise _Fatal(f"a buffer lives to the end of the block that allocates it, and this op frees one: "
                             f"{freed[0]}")
            mt = MemRefType(v.type)
            if not in_scratchpad(v.type):
                raise _Fatal(f"an alloc outside the scratchpad (memory space {mt.memory_space}) "
                             f"survived pytorchsim-bufferize; nothing places it: {op}")
            if any(d == ShapedType.get_dynamic_size() for d in mt.shape):
                raise _Fatal(f"a scratchpad alloc of dynamic shape has no static slot: {op}")


def _verify_aliases_are_views(value):
    """Every memref an op makes from `value` is a view of it, and no loop or branch hands one on."""
    from mlir.dialects import memref
    for use in value.uses:
        owner = op_of(use.owner)
        if owner.name.startswith("scf."):
            raise _Fatal(f"a scratchpad buffer goes on through {owner.name}: which one is behind it would depend on "
                         f"which way the program goes, and a static layout cannot follow it: {owner}")
        mem_results = [r for r in owner.results if is_memref(r.type)]
        if not mem_results or isinstance(owner.opview, memref.MemorySpaceCastOp):
            continue
        if not is_view(owner):
            _refuse_not_a_view(owner)
        for r in mem_results:
            _verify_aliases_are_views(r)


def _refuse_not_a_view(owner):
    raise _Fatal(
        f"op '{owner.name}' produces a memref from a scratchpad "
        f"buffer but is not a view that keeps axis 0 on the lanes, so "
        f"the buffer's layout says nothing about it: {owner}")


def _build_copy_into(src, dst):
    from mlir.dialects import linalg
    from mlir.ir import (
        AffineMap, AffineMapAttr, ArrayAttr, DenseI32ArrayAttr, InsertionPoint, MemRefType, Operation)
    rank = len(MemRefType(src.type).shape)
    ident = AffineMapAttr.get(AffineMap.get_identity(rank))
    gen = Operation.create(
        "linalg.generic", results=[], operands=[src, dst],
        attributes={"indexing_maps": ArrayAttr.get([ident, ident]),
                    "iterator_types": ArrayAttr.get([parallel_iterator()] * rank),
                    "operandSegmentSizes": DenseI32ArrayAttr.get([1, 1])},
        regions=1)
    elt = MemRefType(src.type).element_type
    blk = gen.regions[0].blocks.append(elt, MemRefType(dst.type).element_type)
    with InsertionPoint(blk):
        linalg.YieldOp([blk.arguments[0]])
    return gen
