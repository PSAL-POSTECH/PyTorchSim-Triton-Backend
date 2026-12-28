"""pytorchsim-lower-scratchpad-accesses: a transfer whose DRAM side is a scratchpad argument's slot moves nothing: a
tile read is a view of the slot and one stored is written there by the op or layout conversion that makes it, where no
access of the slot comes between; else the tile is copied from or to that view by a linalg.generic. A tile read that
starts off lane 0 is no view: convert_layouts carry its lanes across."""
from ...dialect.pytorchsim import ConvertLayoutOp, TransferOp, effects_on, is_load
from ...support.bank_layout import is_uniform_shape
from ...support.ir_utils import (
    const_index, const_int, ends_lifetime, funcs, indexing_maps, int_array, is_view, iterator_types, name_of, op_of,
    operand_segments, parallel_iterator, producer, reassoc_groups, walk)
from ...support.layout_convert import kind_of, perm_of
from ...support.passes import pass_name
from ...support.scratchpad_arguments import ArgumentAccessRefused, argument_slots, is_scratchpad_access, slot_of
from .materialize_layouts import divisor

NAME = pass_name(__name__)


def run(module, **_):
    from mlir.ir import Location
    from mlir.passmanager import PassManager
    slots = argument_slots(module)
    if slots:
        with Location.unknown():
            for func in funcs(module):
                _lower(func, slots)
        PassManager.parse("builtin.module(func.func(canonicalize,cse))").run(module.operation)
    return module


def _lower(func, layouts):
    order = walk(func.operation)
    at = {o: n for n, o in enumerate(order)}
    accesses = [_Access(o, layouts) for o in order if o.name == TransferOp.OPERATION_NAME and is_scratchpad_access(o)]
    stores = [a for a in accesses if not a.load]
    for a in stores:
        a.writer = _direct_writer(a, accesses, at)
        a.converted = a.writer is None
        a.writer = a.writer or _converting_writer(a, accesses, at)
    for a in accesses:
        if a.load and a.starts_off_lane_0:
            _convert_across_lanes(a)
            a.op.erase()
    loads = [a for a in accesses if a.load and not a.starts_off_lane_0]
    views = [_reads_a_view(a, stores, at) for a in loads]
    for a, reads_view in zip(loads, views):
        if reads_view:
            for s in stores:
                s.tile = a.view if s.tile == a.tile else s.tile
            reshapes = _reshapes_of(a.tile, a.view.type) if a.view.type != a.tile.type else []
            _drop_buffer(a.tile, a.view)
            for o, ty in reshapes:
                o.results[0].set_type(ty)
        else:
            _copy(a)
        a.op.erase()
    for a in stores:
        if a.writer is None:
            _copy(a)
        elif a.converted:
            _convert_into_the_slot(a)
        else:
            _write_the_slot(a)
        a.op.erase()


class _Access:
    """One access of a slot: its tile (a memref), the region of it that moves, and `view`, the slot seen as the tile."""

    def __init__(self, op, layouts):
        self.op, self.load = op, is_load(op)
        self.slot, self.tile = slot_of(op.operands[0]), op.operands[2]
        self.layout, self.writer, self.converted = layouts[self.slot], None, False
        tx = op.opview
        self.shape = list(self.tile.type.shape)
        self.steps = list(int_array(tx.dram_strides))
        boxes = [list(int_array(b)) for b in tx.subview] if tx.subview is not None else [[]] * len(self.shape)
        self.boxes = {a: tuple(b) for a, b in enumerate(boxes) if b}
        dims, bounds = list(int_array(tx.bounded_dims)) if tx.bounded_dims is not None else [], list(tx.bounds)
        self.bounds = {a: (bounds[2 * i], bounds[2 * i + 1]) for i, a in enumerate(dims)}
        self.strides = self._strides()
        self.start, self.column = self._start()
        self._view = None

    def refuse(self, why):
        raise ArgumentAccessRefused(f"{self.slot}, {self.layout.columns} columns by {self.layout.rows} rows over the "
                                    f"lanes, is accessed by a tile {why}: {self.op}")

    def _strides(self):
        """The step in a lane's slot of each tile axis: the lane axis's is a lane round's, a unit axis's what a
        contiguous tile has there."""
        columns, lanes, pitch = self.layout.columns, self.layout.lanes, self.layout.padded_rows
        out, run = [], 1
        for a in reversed(range(len(self.shape))):
            n, step = self.shape[a], self.steps[a]
            if n == 1:
                stride = run
            elif a == 0:
                if step != 1 or lanes < columns < n or columns < lanes < n:
                    self.refuse(f"whose lane axis steps {step} over {n} elements")
                stride = self.layout.rows_per_lane if n <= lanes else 1 if columns == lanes else pitch
                if n > lanes and max(out, default=0) > stride:
                    self.refuse("whose lane rounds are not its outermost axis")
            elif step % columns == 0:
                stride = step // columns
            elif step % lanes == 0 and step < columns:
                stride = step // lanes * pitch
            else:
                self.refuse(f"whose axis {a} steps {step} elements, across the lanes")
            out.insert(0, stride)
            run = stride * n
        if is_uniform_shape(self.shape) and columns != 1:
            self.refuse("that one lane holds")
        return out

    def _start(self):
        """The tile's first element as (a multiple of the lanes, an int or an index value; the constant past it)."""
        start, constant = self.op.operands[1], 0
        while name_of(producer(start)) == "arith.addi":
            a, b = producer(start).operands
            c = const_int(b) if const_int(a) is None else const_int(a)
            if c is None:
                break
            start, constant = b if const_int(b) is None else a, constant + c
        whole = const_int(start)
        if whole is not None:
            start, constant = 0, constant + whole
        elif divisor(start) % self.layout.lanes:
            return self.op.operands[1], 0
        return start, constant

    @property
    def starts_off_lane_0(self):
        return self.column % self.layout.lanes != 0

    @property
    def offset(self):
        """The lane row the tile starts at, an int or an index value; refused when it may start off lane 0."""
        start = self.op.operands[1]
        first = const_int(start)
        if first is not None and first < 0 or first is None and any(const_int(lo) != 0 for lo, _ in self.bounds.values()):
            self.refuse("that may start before the tensor")
        return self.offset_of(start)

    def element(self, k):
        """The tensor's element `k` past the multiple of the lanes the tile starts from, an int or an index value."""
        from mlir.dialects import arith
        return k if self.start == 0 else self.start if k == 0 else arith.AddIOp(self.start, const_index(k)).result

    def offset_of(self, start):
        """The lane row of the tensor's element `start`, an int or an index value; refused when it may be off lane 0."""
        from mlir.dialects import arith
        columns, lanes, pitch = self.layout.columns, self.layout.lanes, self.layout.padded_rows
        first = const_int(start)
        if first is not None:
            lane, row = self.layout.position(first)
            if lane:
                self.refuse(f"that starts in lane {lane}")
            return row
        step = divisor(start)
        over = lambda op, v, n: v if n == 1 and op is arith.DivUIOp else op(v, const_index(n)).result
        if step % columns == 0:
            return over(arith.DivUIOp, start, columns)
        if step % lanes or columns % lanes and self.layout.rows != 1:
            self.refuse(f"whose first element, a multiple of {step}, may be in any lane")
        if self.layout.rows == 1:
            return over(arith.DivUIOp, start, lanes)
        rounds = over(arith.DivUIOp, arith.RemUIOp(start, const_index(columns)).result, lanes)
        return arith.AddIOp(arith.MulIOp(rounds, const_index(pitch)).result, over(arith.DivUIOp, start, columns)).result

    @property
    def view(self):
        """The slot seen as the tile, made once, beside the access."""
        if self._view is None:
            self._view = self._build_view()
        return self._view

    def _build_view(self):
        from mlir.ir import InsertionPoint, MemRefType
        slot = self.op.operands[0]
        with InsertionPoint(self.op):
            offset = self.offset
            if offset == 0 and slot.type == self.tile.type:
                return slot
            shape = [hi - lo for lo, hi in (self.boxes.get(a, (0, n)) for a, n in enumerate(self.shape))]
            packed = MemRefType(self.tile.type)
            ty = packed if offset == 0 and not self.boxes and list(packed.shape) == shape \
                and packed.get_strides_and_offset() == (self.strides, 0) else None
            return self.build_cast(offset, shape, self.strides, ty)

    def build_cast(self, offset, shape, strides, ty=None):
        """The slot from lane row `offset` as a memref of `shape` and `strides`, of type `ty` where one is given."""
        from mlir.dialects import memref
        from mlir.ir import MemRefType, ShapedType, StridedLayoutAttr
        slot, static = self.op.operands[0], isinstance(offset, int)
        slot_t, at = MemRefType(slot.type), offset if static else ShapedType.get_dynamic_stride_or_offset()
        ty = ty or MemRefType.get(shape, slot_t.element_type, StridedLayoutAttr.get(at, strides), slot_t.memory_space)
        return memref.ReinterpretCastOp(ty, slot, [] if static else [offset], [], [], [at], shape, strides).result

    def region(self):
        """({axis: (low, high)} the static part of what moves, [(axis, low, high)] what is bounded at run time or along
        the lanes, whether nothing moves), both in the tile's coordinates."""
        box, masked = dict(self.boxes), []
        for a, (lo, hi) in self.bounds.items():
            c_lo, c_hi = const_int(lo), const_int(hi)
            if a in self.boxes:
                return box, [], True
            if c_lo is None or c_hi is None or a == 0:
                if (c_lo, c_hi) != (0, self.shape[a]):
                    masked.append((a, lo, hi))
            elif c_lo >= c_hi:
                return box, [], True
            else:
                box[a] = (c_lo, c_hi)
        return box, masked, False

    def fills_its_padding(self):
        """Whether what the tile holds past the bounds of a store lies in the slot's padding: each bound starts at 0
        and ends with the tensor's rows, columns or lane rounds."""
        first = const_int(self.op.operands[1])
        for a, (lo, hi) in self.bounds.items():
            n, step, end = self.shape[a], self.steps[a], const_int(hi)
            if const_int(lo) == 0 and end is not None and end >= n:
                continue
            if const_int(lo) != 0 or end is None or first is None:
                return False
            row, column = divmod(first, self.layout.columns)
            if step % self.layout.columns == 0:
                step //= self.layout.columns
                if self.layout.rows == 1 or row + end * step != self.layout.rows or \
                        row + (n - 1) * step >= self.layout.padded_rows:
                    return False
            elif self.layout.rows != 1 and a != 0 or column + end * step < self.layout.columns or \
                    (column + n * step - 1) // self.layout.lanes >= self.layout.rows_per_lane // self.layout.padded_rows:
                return False
        return True


def _convert_across_lanes(a):
    """The tile of load `a`, which starts off lane 0 of the slot, made by a convert_layout for each lane round it reads,
    one of whose two ends starts at lane 0; the rest of the tile holds the pad."""
    from mlir.dialects import linalg
    from mlir.ir import InsertionPoint
    if a.boxes:
        a.refuse("off lane 0 that fills a part of itself")
    box, masked, empty = a.region()
    for k, lo, hi in masked:
        if k or const_int(lo) is None or const_int(hi) is None:
            a.refuse("off lane 0 with bounds of run time")
        box[0], empty = (const_int(lo), const_int(hi)), empty or const_int(lo) >= const_int(hi)
    low, high = box.pop(0, (0, a.shape[0]))
    row, column = divmod(a.column + low, a.layout.columns)
    if row < 0 or column + high - low > a.layout.columns or a.layout.rows != 1 and divisor(a.start) % a.layout.columns:
        a.refuse("whose lane axis leaves a row of the tensor")
    with InsertionPoint(a.op):
        if a.bounds:
            linalg.fill(_pad_of(a), outs=[a.tile])
        while low < high and not empty:
            lane = column % a.layout.lanes
            width = min(a.layout.lanes - lane, high - low)
            if lane and low:
                a.refuse(f"whose element {low} is in lane {lane}")
            _convert_lanes(a, a.element(row * a.layout.columns + column - lane), lane, low, width, box)
            low, column = low + width, column + width


def _convert_lanes(a, start, lane, low, width, box):
    """`width` lanes of the slot from `lane` on, in the lane round that starts at element `start`, carried to the tile
    of `a` from its lane `low` on, over the part `box` of the tile's other axes."""
    into = low != 0
    shape = [width if into else min(a.layout.lanes, a.layout.columns), *a.shape[1:]]
    slot, tile = a.build_cast(a.offset_of(start), shape, a.strides), a.tile
    whole = {k: box.get(k, (0, n)) for k, n in enumerate(a.shape) if k}
    if into:
        slot = _part(slot, whole, shape)
    else:
        tile = _part(tile, {0: (0, width), **whole}, a.shape)
    axes = list(range(len(shape)))
    ConvertLayoutOp(None, slot, tile, axes, axes,
                    static_offsets=[low if into else lane, *(lo for lo, _ in whole.values())],
                    static_sizes=[width, *(hi - lo for lo, hi in whole.values())], static_strides=[1] * len(shape),
                    into_window=into)


def _users(buffer):
    """The uses of `buffer` but the one that frees it."""
    return [u for u in buffer.uses if not ends_lifetime(op_of(u.owner), buffer)]


def _may_write(op, use):
    """Whether `op` states that it writes the buffer it takes at `use`, or states nothing it does to it."""
    effects = effects_on(op, op.operands[use.operand_number])
    return "write" in effects or not effects


def _in_block(op, block):
    """`op`, or the op of `block` it is inside; None when it is outside."""
    while op is not None and op.block != block:
        op = op_of(op.parent) if op.parent is not None and op.parent.name != "func.func" else None
    return op


def _end(op, at):
    """The place of the last op `op`, a loop or a branch, holds; any other op's own."""
    return max(at[o] for o in walk(op) if o in at) if op.name.startswith("scf.") else at[op]


def _is_alloc(v):
    return name_of(producer(v)) == "memref.alloc"


def _direct_writer(a, accesses, at):
    """The one linalg op that makes the tile store `a` takes, when it may write the slot itself: it writes all of the
    tile and only `a` reads it, in one block, and the slot is not accessed from there to `a`; else None."""
    if not _is_alloc(a.tile) or a.region()[2] or a.bounds and not a.fills_its_padding() or a.boxes:
        return None
    users = [u for u in _users(a.tile) if op_of(u.owner) != a.op]
    if len(users) != 1:
        return None
    writer, slot = op_of(users[0].owner), users[0].operand_number
    if not _writes_unread(writer, slot, a) or writer.block != a.op.block:
        return None
    if not at[writer] < at[a.op] or any(
            o.slot == a.slot and o is not a and at[writer] <= at[o.op] < at[a.op] for o in accesses):
        return None
    return writer


def _converting_writer(a, accesses, at):
    """The convert_layout that alone writes the tile store `a` takes, or the buffer that tile is without its unit axes,
    when it may write the slot what `a` moves: a region from the tile's start that is one run of a lane of its source,
    the slot not accessed from there to `a`; else None."""
    box, masked, empty = a.region()
    if a.boxes or masked or empty or any(lo for lo, _ in box.values()):
        return None
    buffer, last = a.tile, a.op
    if name_of(producer(buffer)) in ("memref.collapse_shape", "memref.expand_shape"):
        last = producer(buffer)
        buffer = last.operands[0]
        if [op_of(u.owner) for u in a.tile.uses] != [a.op]:
            return None
    axes = _axes_without_units(list(a.tile.type.shape), list(buffer.type.shape))
    writers = [op_of(u.owner) for u in _users(buffer) if op_of(u.owner) != last]
    if not _is_alloc(buffer) or axes is None or len(writers) != 1:
        return None
    convert = writers[0]
    if convert.name != ConvertLayoutOp.OPERATION_NAME or convert.operands[1] != buffer or \
            kind_of(convert) != "relayout" or convert.block != a.op.block or not at[convert] < at[a.op]:
        return None
    if any(o.slot == a.slot and o is not a and at[convert] <= at[o.op] < at[a.op] for o in accesses):
        return None
    sizes = _region_of_source(convert, {axes[k]: hi for k, (_, hi) in box.items() if k in axes})
    shape = list(convert.operands[0].type.shape)
    cut = [k for k, n in enumerate(sizes) if n != shape[k]]
    if cut and (len(cut) > 1 or cut[0] == 0 or any(n != 1 for n in shape[1:cut[0]])):
        return None
    return convert


def _axes_without_units(shape, other):
    """{axis of `shape`: axis of `other`} of the axes longer than one, in order, or None when they differ."""
    mine, theirs = ([k for k, n in enumerate(s) if n != 1] for s in (shape, other))
    return dict(zip(mine, theirs)) if [shape[k] for k in mine] == [other[k] for k in theirs] else None


def _region_of_source(convert, ends):
    """The sizes of the part of `convert`'s source that lands before `ends` {axis of its destination: end}."""
    src_perm, dst_perm = perm_of(convert, "src_perm"), perm_of(convert, "dst_perm")
    sizes = list(convert.operands[0].type.shape)
    for axis, end in ends.items():
        sizes[src_perm.index(dst_perm[axis])] = end
    return sizes


def _convert_into_the_slot(a):
    """The convert_layout that makes store `a`'s tile writes what `a` moves of it into the slot; the tile goes."""
    from mlir.ir import InsertionPoint
    convert, box = a.writer, a.region()[0]
    buffer = convert.operands[1]
    shape = list(buffer.type.shape)
    axes, strides, run = _axes_without_units(shape, a.shape), [], 1
    ends = {k: box[t][1] for k, t in axes.items() if t in box}
    for k in reversed(range(len(shape))):
        strides.insert(0, a.strides[axes[k]] if k in axes else run)
        shape[k] = ends.get(k, shape[k])
        run = strides[0] * shape[k]
    with InsertionPoint(a.op):
        view = a.build_cast(a.offset, shape, strides)
    _move_before(producer(view), convert)
    source, sizes = convert.operands[0], _region_of_source(convert, ends)
    with InsertionPoint(convert):
        convert.operands[0] = _part(source, {k: (0, n) for k, n in enumerate(sizes)}, list(source.type.shape))
    convert.operands[1] = view
    for o in [op_of(u.owner) for u in buffer.uses if ends_lifetime(op_of(u.owner), buffer)]:
        o.erase()


def _writes_unread(op, k, a):
    """Whether `op` writes all of the tile it takes at operand `k` and reads none of it: a linalg op, a DMA, or a
    layout conversion into the tile of store `a` when the slot is that tile, whole and from its start."""
    if op.name == TransferOp.OPERATION_NAME:
        return is_load(op) and not is_scratchpad_access(op) and k == 2 and op.opview.subview is None
    if op.name == ConvertLayoutOp.OPERATION_NAME:
        return k == 1 and a.view.type == a.tile.type and not any(
            n in op.attributes for n in ("into_window", "static_offsets"))
    if not op.name.startswith("linalg.") or "operandSegmentSizes" not in op.attributes:
        return False
    args = op.regions[0].blocks[0].arguments
    return k >= operand_segments(op)[0] and len(args) == len(op.operands) and not list(args[k].uses)


def _reads_a_view(a, stores, at):
    """Whether every op that reads the tile of load `a`, or a view of it, may read the slot instead: the load is the
    tile's one writer and whole, its readers follow it in its block, and none comes after a write of the slot but one
    that writes in place. Where the slot's view is of another type than the tile, only reshapes stand between."""
    box, masked, empty = a.region()
    if not _is_alloc(a.tile) or box or masked or empty:
        return False
    same = a.view.type == a.tile.type
    if not same and _reshapes_of(a.tile, a.view.type) is None:
        return False
    last, readers = at[a.op], []
    for u in _users(a.tile):
        o = op_of(u.owner)
        if o == a.op:
            continue
        for r in _through_views(o.results[0]) if is_view(o) else [u]:
            reader = op_of(r.owner)
            host = _in_block(reader, a.op.block)
            if host is None or at[host] < at[a.op] or _may_write(reader, r) or \
                    reader.name in ("scf.for", "scf.while", "scf.yield") or not same and not (
                    reader.name.startswith("linalg.") or reader.name == TransferOp.OPERATION_NAME):
                return False
            readers.append((reader, r.operand_number, host))
            last = max(last, _end(host, at))
    for s in stores:
        if s.slot != a.slot:
            continue
        wrote = s.writer or s.op
        if not at[a.op] < at[wrote] <= last:
            continue
        after = [r for r in readers if _end(r[2], at) >= at[wrote]]
        if s.writer is None or any(o != wrote or h != wrote or not _in_place(wrote, k, s, a) for o, k, h in after) \
                or last > at[wrote]:
            return False
    return True


def _reshapes_of(v, ty):
    """[(reshape, the type of its result)] of every view of `v` when `v` is of type `ty`; None when one is no reshape or
    has no strided type there."""
    out = []
    for o in [op_of(u.owner) for u in _users(v)]:
        if is_view(o):
            to = _reshaped_type(o, ty)
            rest = _reshapes_of(o.results[0], to) if to is not None else None
            if rest is None:
                return None
            out += [(o, to)] + rest
    return out


def _reshaped_type(o, ty):
    """The type of the result of `o`, an expand_shape or collapse_shape, when its source is of the strided type `ty`;
    None for any other op and where the axes `o` collapses are not one run of `ty`."""
    from mlir.ir import MemRefType, StridedLayoutAttr
    if o.name not in ("memref.expand_shape", "memref.collapse_shape"):
        return None
    source, result = MemRefType(ty), MemRefType(o.results[0].type)
    (steps, offset), strides = source.get_strides_and_offset(), []
    for k, group in enumerate(reassoc_groups(o)):
        if o.name == "memref.expand_shape":
            run, inner = steps[k], []
            for a in reversed(group):
                inner.insert(0, run)
                run *= result.shape[a]
            strides += inner
        else:
            long = [a for a in group if source.shape[a] != 1]
            if any(steps[a] != steps[b] * source.shape[b] for a, b in zip(long, long[1:])):
                return None
            strides.append(steps[long[-1] if long else group[0]])
    return MemRefType.get(result.shape, result.element_type, StridedLayoutAttr.get(offset, strides),
                          result.memory_space)


def _through_views(v):
    out = []
    for u in _users(v):
        o = op_of(u.owner)
        out += _through_views(o.results[0]) if is_view(o) else [u]
    return out


def _in_place(op, k, store, load):
    """Whether linalg op `op` reads its operand `k`, load `load`'s tile and no view of it, element for element as it
    writes `store`'s."""
    maps, iters = indexing_maps(op), iterator_types(op)
    if maps is None or iters is None or any(t != parallel_iterator() for t in iters):
        return False
    out = next(i for i, v in enumerate(op.operands) if v == store.tile)
    return op.operands[k] == load.tile and maps[k] == maps[out] and load.strides == store.strides and (
        load.op.operands[1] == store.op.operands[1]
        or None is not const_int(load.op.operands[1]) == const_int(store.op.operands[1]))


def _drop_buffer(buffer, instead):
    """Every use of the alloc `buffer` made one of `instead`, its life gone; the transfer about to be erased keeps
    it."""
    for u in list(buffer.uses):
        o = op_of(u.owner)
        if ends_lifetime(o, buffer):
            o.erase()
        elif o.name != TransferOp.OPERATION_NAME or not is_scratchpad_access(o) or u.operand_number != 2:
            o.operands[u.operand_number] = instead


def _write_the_slot(a):
    """The writer of store `a`'s tile writes the slot: its view stands where the writer does."""
    view = a.view
    made = producer(view)
    if made != producer(a.op.operands[0]):
        _move_before(made, a.writer)
    _drop_buffer(a.tile, view)


def _move_before(op, where):
    """`op` before `where` in one block, with the ops it is computed from that stand after it."""
    block = where.block
    if op is None or op.block != block or op.is_before_in_block(where):
        return
    for v in op.operands:
        _move_before(producer(v), where)
    op.move_before(where)


def _copy(a):
    """The region access `a` moves copied between its tile and the slot by one linalg.generic; the rest of a tile read
    holds the pad."""
    from mlir.dialects import linalg
    from mlir.ir import InsertionPoint
    box, masked, empty = a.region()
    with InsertionPoint(a.op):
        pad = _pad_of(a) if a.load and a.bounds else None
        if pad is not None and (empty or box != a.boxes):
            linalg.fill(pad, outs=[_part(a.tile, a.boxes, a.shape)])
        if empty:
            return
        tile = _part(a.tile, box, a.shape)
        inner = {k: v for k, v in box.items() if k not in a.boxes}
        view = _part(a.view, inner, list(a.view.type.shape))
        src, dst = (view, tile) if a.load else (tile, view)
        _build_masked_copy(src, dst, [(k, lo, hi) for k, lo, hi in masked], pad)


def _part(v, box, shape):
    """The rectangle `box` {axis: (low, high)} of memref `v`."""
    from mlir.dialects import memref
    if all(box.get(a, (0, n)) == (0, n) for a, n in enumerate(shape)):
        return v
    lows = [box.get(a, (0, n))[0] for a, n in enumerate(shape)]
    sizes = [hi - lo for lo, hi in (box.get(a, (0, n)) for a, n in enumerate(shape))]
    return memref.subview(v, lows, sizes, [1] * len(shape))


def _pad_of(a):
    """The scalar a masked read leaves past its bounds."""
    from mlir.dialects import arith
    from mlir.ir import FloatType, IntegerAttr, IntegerType, MemRefType
    tx, elem = a.op.opview, MemRefType(a.tile.type).element_type
    width = elem.width
    word = IntegerType.get_signless(width)
    if tx.dyn_pad is not None:
        bits = tx.dyn_pad if width == 64 else arith.TruncIOp(word, tx.dyn_pad).result
    else:
        raw = (IntegerAttr(tx.pad).value if tx.pad is not None else 0) & ((1 << width) - 1)
        bits = arith.ConstantOp(word, IntegerAttr.get(word, raw - (1 << width) if raw >> (width - 1) else raw)).result
    return arith.BitcastOp(elem, bits).result if isinstance(elem, FloatType) else bits


def _build_masked_copy(src, dst, masked, pad):
    """A linalg.generic that writes `src` into `dst` where every index of `masked` [(axis, low, high)] is in [low,
    high), and elsewhere `pad`, or what `dst` held when that is None."""
    from mlir.dialects import arith, linalg
    from mlir.ir import (
        AffineMap, AffineMapAttr, ArrayAttr, DenseI32ArrayAttr, IndexType, InsertionPoint, IntegerAttr, IntegerType,
        MemRefType, Operation)
    t = MemRefType(src.type)
    ident = AffineMapAttr.get(AffineMap.get_identity(len(t.shape)))
    gen = Operation.create(
        "linalg.generic", results=[], operands=[src, dst],
        attributes={"indexing_maps": ArrayAttr.get([ident, ident]),
                    "iterator_types": ArrayAttr.get([parallel_iterator()] * len(t.shape)),
                    "operandSegmentSizes": DenseI32ArrayAttr.get([1, 1])}, regions=1)
    block = gen.regions[0].blocks.append(t.element_type, t.element_type)
    with InsertionPoint(block):
        keep = None
        for axis, low, high in masked:
            k = Operation.create("linalg.index", results=[IndexType.get()],
                                 attributes={"dim": IntegerAttr.get(IntegerType.get_signless(64), axis)}).results[0]
            for pred, bound in ((arith.CmpIPredicate.sge, low), (arith.CmpIPredicate.slt, high)):
                if pred == arith.CmpIPredicate.sge and const_int(bound) == 0:
                    continue
                inside = arith.CmpIOp(pred, k, bound).result
                keep = inside if keep is None else arith.AndIOp(keep, inside).result
        x, held = block.arguments
        linalg.YieldOp([x if keep is None else arith.SelectOp(keep, x, held if pad is None else pad).result])
