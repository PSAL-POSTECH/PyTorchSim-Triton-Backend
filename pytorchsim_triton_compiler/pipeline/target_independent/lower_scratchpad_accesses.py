"""pytorchsim-lower-scratchpad-accesses: a transfer whose DRAM side is a scratchpad argument's slot moves nothing: a
tile read is a view of the slot and one stored is written there by the op or layout conversion that makes it, where no
access of the slot comes between; else the tile is copied from or to that view by a linalg.generic. A tile that has
its elements on other lanes than the slot does is copied through a buffer that has them on the slot's, and a layout
conversion shifts them over the lanes between the two."""
import math
from typing import NamedTuple

from ...dialect.pytorchsim import ConvertLayoutOp, TransferOp, effects_on, is_load
from ...support.bank_layout import allocate_in, build_a_scratchpad_alloc, row_major
from ...support.descriptor import read_delinearization
from ...support.ir_utils import (
    add_linear, const_index, const_int, funcs, get_op_in_block, indexing_maps, int_array, is_view, iterator_types,
    linear, name_of, op_of, operand_segments, parallel_iterator, producer, reassoc_groups, walk)
from ...support.layout_convert import kind_of, perm_of
from ...support.liveness import highest, program_ids
from ...support.passes import pass_name
from ...support.scratchpad_arguments import ArgumentAccessRefused, argument_slots, is_scratchpad_access, slot_of
from ..common.verify_scratchpad_containment import Ranges
from .materialize_layouts import divisor

NAME = pass_name(__name__)


def run(module, grid=(), **_):
    from mlir.ir import Location
    from mlir.passmanager import PassManager
    slots = argument_slots(module)
    if slots:
        with Location.unknown():
            for func in funcs(module):
                _lower(func, slots, grid)
        PassManager.parse("builtin.module(func.func(canonicalize,cse))").run(module.operation)
    return module


def _lower(func, layouts, grid):
    order = walk(func.operation)
    at = {o: n for n, o in enumerate(order)}
    known = Ranges(func, known=program_ids(func, grid)).known
    accesses = [_Access(o, layouts, known) for o in order
                if o.name == TransferOp.OPERATION_NAME and is_scratchpad_access(o)]
    stores = [a for a in accesses if not a.load]
    for a in stores:
        if a.shift is not None:
            continue
        a.writer = _direct_writer(a, accesses, at)
        a.converted = a.writer is None
        a.writer = a.writer or _converting_writer(a, accesses, at)
    loads = [a for a in accesses if a.load]
    views = [a.shift is None and _reads_a_view(a, stores, at) for a in loads]
    for a, reads_view in zip(loads, views):
        if a.shift is not None:
            _load_shifted(a, func)
        elif reads_view:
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
        if a.shift is not None:
            _store_shifted(a, func)
        elif a.writer is None:
            _copy(a)
        elif a.converted:
            _convert_into_the_slot(a)
        else:
            _write_the_slot(a)
        a.op.erase()


class _Shift(NamedTuple):
    """How a tile lies beside a slot that has its elements on other lanes: the first that moves, at `low` of the tile's
    lane axis, is in the slot's lane `lane` (None: the start's column, around the lanes) of a lane round that begins
    `rounds[0]` elements after the start, and the `moved` from there on reach into every round of `rounds`."""
    low: int
    lane: int | None
    moved: int
    rounds: list


class _Access:
    """One access of a slot: its tile (a memref), the region of it that moves, which ends at or before `ends`, and
    `view`, the slot seen as the tile without its `repeated` axes, those along which it stays on one element."""

    def __init__(self, op, layouts, known):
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
        self.ends = [self._get_end(a, known) for a in range(len(self.shape))]
        self.empty = any(a in self.boxes or self.ends[a] == 0 for a in self.bounds)
        self.repeated = [a for a, step in enumerate(self.steps) if step == 0 and self.ends[a] > 1]
        self.shift = None
        self.strides = self._get_strides(known) if not self.empty else [0] * len(self.shape)
        if self.strides is None:
            self.shift, self.strides = self._get_shift(known)
        self._view = None

    def _get_end(self, a, known):
        """Where what moves along tile axis `a` ends, by the ranges of its bound and the tensor's own end."""
        if a in self.boxes:
            return self.boxes[a][1] - self.boxes[a][0]
        if a not in self.bounds:
            return self.shape[a]
        (low, high), step = self.bounds[a], self.steps[a]
        end = highest(linear(high, {}, casts=True), known)
        if None not in (end, const_int(low)) and end <= const_int(low):
            return 0
        left = self.layout.rows * self.layout.columns - (const_int(self.op.operands[1]) or 0)
        left -= sum(min(0, (n - 1) * s) for n, s in zip(self.shape, self.steps))        # an axis may step backwards
        return max(0, min(self.shape[a], *([end] if end is not None else []), *([-(-left // step)] if step > 0 else [])))

    def _get_strides(self, known):
        """The step in a lane's slot of each tile axis (ScratchpadLayout.strides), 0 for a repeated one; None where the
        slot does not have the tile's elements in the tile's lanes."""
        start = self.op.operands[1]
        first = const_int(start)
        if read_delinearization(self.op) or not self.load and self.repeated or not (
                all(const_int(lo) == 0 for lo, _ in self.bounds.values()) if first is None else first >= 0):
            return None
        return self.layout.strides(self.shape, self.steps, self.ends, first, divisor(start),
                                   None if first is not None else self._get_last_column(known))

    def _get_shift(self, known):
        """(_Shift, the strides of a view of one lane round) of a tile the slot has on other lanes, at most a lane round of
        it; refused where the slot has it in no lanes that many further on, or a run-time start may split it anew."""
        columns, lanes, wraps = self.layout.columns, self.layout.lanes, read_delinearization(self.op)
        terms, first = linear(self.op.operands[1], {}, casts=True)
        n = self.shape[0] if self.shape else 1
        low = const_int(self.bounds[0][0]) or 0 if 0 in self.bounds else 0
        period = min(columns, lanes) if self.layout.rows != 1 else lanes        # the columns a start's lane repeats after
        step, last = math.gcd(columns, *(k * divisor(v) for v, k in terms.items())), None
        aligned = columns % lanes == 0 or columns < lanes or self.layout.rows == 1
        if self.boxes or not 1 < n <= lanes or not self.load and self.repeated or wraps and (
                not self.load or self.bounds or columns % lanes or list(wraps) != [0]
                or tuple(wraps[0]) != ((0, 1, lanes, wraps[0][0].phase),)):
            self.refuse()
        lows = {a: const_int(lo) for a, (lo, _) in self.bounds.items()}
        if terms:       # what moves may start past the tile's start over the lanes alone, from a lane known here
            inside = lows.pop(0, 0) is not None and not any(v != 0 for v in lows.values()) and (
                not low or step % period == 0 and first + low >= 0 and low < self.ends[0])
        else:
            inside = 0 <= first + low < self.layout.rows * columns and low < self.ends[0]
        if not inside:
            self.refuse()
        if wraps:       # every lane of one round, from `phase` lanes on
            shift = _Shift(0, wraps[0][0].phase, lanes, [-wraps[0][0].phase])
            end = lanes
        elif self.steps[0] != 1:
            self.refuse()
        elif step % period == 0 or not terms:
            lane, moved = (first + low) % columns % lanes, self.ends[0] - low
            end = lane + moved
            shift = _Shift(low, lane, moved, [low - lane + q * lanes for q in range(-(-end // lanes))])
            if end > lanes and 0 in self.bounds and const_int(self.bounds[0][1]) is None:
                self.refuse()       # the second round may lie past the slot where nothing of it moves
        else:
            step, moved = math.gcd(step, first, period), self.ends[0]
            if moved > step or not aligned:
                self.refuse()
            end, shift = period - step + moved, _Shift(0, None, moved, [0])
        if terms and not wraps:
            last = self._get_last_column(known, low)
        for q, by in enumerate(shift.rounds):
            at = first + by
            strides = self.layout.strides(
                [lanes, *self.shape[1:]], self.steps, [min(lanes, end - q * lanes), *self.ends[1:]], None if terms else at,
                period if shift.lane is None else math.gcd(step, at), last)
            if strides is None:
                self.refuse()
        return shift, strides

    def refuse(self):
        raise ArgumentAccessRefused(
            f"{self.slot}, {self.layout.columns} columns by {self.layout.rows} rows over the lanes, is accessed by "
            f"a tile whose elements it does not hold a step apart along each axis, in the tile's lanes or as many lanes "
            f"on from each: {self.op}")

    def _get_last_column(self, known, low=0):
        """The last column of its row an element that moves has, or None where that is not known: the most the start's
        column and the bounds' ends add up to. A range of each alone would put the longest run at the farthest start."""
        columns, none = self.layout.columns, ({}, 0)
        terms, constant = linear(self.op.operands[1], {}, casts=True)
        constant += low
        last = {v: k for v, k in terms.items() if k % columns}, constant % columns      # the other terms pick the row
        below = highest(add_linear(none, last, -1), known)
        for a, n in enumerate(self.shape):
            end = linear(self.bounds[a][1], {}, casts=True) if a in self.bounds else ({}, n)
            last = add_linear(last, add_linear(end, ({}, 1 + (low if a == 0 else 0)), -1), self.steps[a] % columns)
        return None if below is None or below > 0 else highest(last, known)

    def get_offset(self, by=0):
        """The lane row of the element `by` after the tile's start, an int or an index value."""
        from mlir.dialects import arith
        start, layout = self.op.operands[1], self.layout
        columns, lanes, pitch = layout.columns, layout.lanes, layout.padded_rows
        if layout.rows * columns == 1:
            return 0
        if const_int(start) is not None:
            return self.layout.position(const_int(start) + by)[1]
        over = lambda op, v, n: v if n == 1 and op is arith.DivUIOp else op(v, const_index(n)).result
        multiple, start = math.gcd(divisor(start), by), _plus(start, by)
        if multiple % columns == 0:
            return over(arith.DivUIOp, start, columns)
        if self.layout.rows == 1:
            return over(arith.DivUIOp, start, lanes)
        rounds = over(arith.DivUIOp, arith.RemUIOp(start, const_index(columns)).result, lanes)
        return arith.AddIOp(arith.MulIOp(rounds, const_index(pitch)).result, over(arith.DivUIOp, start, columns)).result

    @property
    def view(self):
        """The slot seen as the tile, made once, beside the access."""
        if self._view is None:
            self._view = self.build_view(self.boxes)
        return self._view

    @property
    def kept_axes(self):
        return [a for a in range(len(self.shape)) if a not in self.repeated]

    def build_view(self, box, by=0):
        """The slot seen as the rectangle `box` {axis: (low, high)} of the tile, or of one that starts `by` elements on; the
        access starts at its own boxes'."""
        from mlir.dialects import arith
        from mlir.ir import InsertionPoint, MemRefType
        slot = self.op.operands[0]
        with InsertionPoint(self.op):
            offset, kept = self.get_offset(by), self.kept_axes
            skipped = sum(box[a][0] * self.strides[a] for a in kept if a in box and a not in self.boxes)
            if skipped:
                offset = offset + skipped if isinstance(offset, int) else \
                    arith.AddIOp(offset, const_index(skipped)).result
            if offset == 0 and slot.type == self.tile.type and not box:
                return slot
            shape = [hi - lo for lo, hi in (box.get(a, (0, self.shape[a])) for a in kept)]
            strides = [self.strides[a] for a in kept]
            packed = MemRefType(self.tile.type)
            ty = packed if offset == 0 and not box and list(packed.shape) == shape \
                and packed.get_strides_and_offset() == (strides, 0) else None
            return self.build_cast(offset, shape, strides, ty)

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
        box, masked, lanes = dict(self.boxes), [], self.layout.lanes
        unread = self.load and self.op.opview.pad is None and self.op.opview.dyn_pad is None
        if self.empty or unread:        # eliminate_unread_padding: nothing reads past the bounds of a read with no pad
            return box, masked, self.empty
        for a, (lo, hi) in self.bounds.items():
            c_lo, c_hi = const_int(lo), const_int(hi)
            if c_lo is None or c_hi is None or a == 0:
                if (c_lo, c_hi) != (0, self.shape[a]):
                    masked.append((a, lo, hi))
                end = self.ends[a] if a else -(-self.ends[a] // lanes) * lanes
                if end < self.shape[a]:
                    box[a] = (0, end)
            else:
                box[a] = (c_lo, c_hi)
        if self._is_cut_short() and all(a != 0 for a, _, _ in masked):
            masked.append((0, 0, self.ends[0]))
        return box, masked, False

    def _is_cut_short(self):
        """Whether the lanes a stored tile leaves idle in its last lane round hold other elements of the tensor."""
        if self.load or not self.shape:
            return False
        low, high = self.boxes.get(0, (0, self.shape[0]))
        return self.layout.is_cut_short(high - low, (const_int(self.op.operands[1]) or 0) % self.layout.columns)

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
        return not self._is_cut_short()


def _plus(v, k):
    """The int or index value `v` with the int `k` added."""
    from mlir.dialects import arith
    return v + k if isinstance(v, int) else arith.AddIOp(v, const_index(k)).result if k else v


def _may_write(op, use):
    """Whether `op` states that it writes the buffer it takes at `use`, or states nothing it does to it."""
    effects = effects_on(op, op.operands[use.operand_number])
    return "write" in effects or not effects


def _end(op, at):
    """The place of the last op `op`, a loop or a branch, holds; any other op's own."""
    return max(at[o] for o in walk(op) if o in at) if op.name.startswith("scf.") else at[op]


def _is_alloc(v):
    return name_of(producer(v)) == "memref.alloc"


def _direct_writer(a, accesses, at):
    """The one linalg op that makes the tile store `a` takes, when it may write the slot itself: it writes all of the
    tile and only `a` reads it, in one block, and the slot is not accessed from there to `a`; else None."""
    if not _is_alloc(a.tile) or a.region()[2] or not a.fills_its_padding() or a.boxes:
        return None
    users = [u for u in a.tile.uses if op_of(u.owner) != a.op]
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
    writers = [op_of(u.owner) for u in buffer.uses if op_of(u.owner) != last]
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
        view = a.build_cast(a.get_offset(), shape, strides)
    _move_before(producer(view), convert)
    source, sizes = convert.operands[0], _region_of_source(convert, ends)
    with InsertionPoint(convert):
        convert.operands[0] = _part(source, {k: (0, n) for k, n in enumerate(sizes)}, list(source.type.shape))
    convert.operands[1] = view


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


def _load_shifted(a, func):
    """The tile of load `a`, which the slot has on other lanes: each lane's own rows of the slot, from the lane round that
    has them, shifted over the lanes into the tile or, where the load is masked, into a buffer the tile is read from."""
    from mlir.ir import InsertionPoint
    box, masked, _ = a.region()
    lanes = a.layout.lanes
    with InsertionPoint(a.op):
        views = [a.build_view({**box, 0: (0, lanes)}, by) for by in a.shift.rounds]
        rows, shape = views[0], list(views[0].type.shape)
        if len(views) > 1 or not _is_one_run(rows):
            rows = _build_buffer(a, func, shape)
            for q, view in enumerate(views):
                lane = a.shift.lane
                mine = [] if len(views) == 1 else [
                    (0, const_index(max(lane - q * lanes, 0)), const_index(min(lane + a.shift.moved - q * lanes, lanes)))]
                _build_masked_copy(view, rows, range(len(shape)), mine, None)
        whole = not box and not masked and not a.repeated
        tile = a.tile if whole else _build_buffer(a, func, [a.shape[0], *shape[1:]])
        _build_lane_shift(rows, tile, _lanes_on(a))
    if not whole:
        _copy(a, tile)


def _store_shifted(a, func):
    """What store `a` moves of its tile, shifted to the lanes the slot has it on and written there by those lanes alone."""
    from mlir.dialects import arith
    from mlir.ir import InsertionPoint
    box, masked, _ = a.region()
    lanes, axes = a.layout.lanes, range(len(a.shape))
    low, high = a.bounds.get(0, (0, a.shape[0]))
    with InsertionPoint(a.op):
        tile = _part(a.tile, box, a.shape)
        shape = list(tile.type.shape)
        if not _is_alloc(tile):
            rows = _build_buffer(a, func, shape)
            _build_masked_copy(tile, rows, axes, [], None)
            tile = rows
        turned = _build_buffer(a, func, [lanes, *shape[1:]])
        on = _lanes_on(a)
        _build_lane_shift(tile, turned, arith.SubIOp(const_index(lanes), on).result)
        first = on if a.shift.lane is None else a.shift.lane - a.shift.low      # the lane of the tile's lane 0, not around
        of = lambda bound, q: _sum(bound if const_int(bound) is None else const_int(bound), first, -q * lanes)
        for q, by in enumerate(a.shift.rounds):
            mine = [(0, of(low, q), of(high, q))] + [m for m in masked if m[0] != 0]
            _build_masked_copy(turned, a.build_view({**box, 0: (0, lanes)}, by), axes,
                               [(k, *(const_index(b) if isinstance(b, int) else b for b in ends)) for k, *ends in mine], None)


def _sum(a, b, k):
    """`a` + `b` + `k`, `a` and `b` each an int or an index value."""
    from mlir.dialects import arith
    if isinstance(b, int):
        return _plus(a, b + k)
    return _plus(b, a + k) if isinstance(a, int) else _plus(arith.AddIOp(a, b).result, k)


def _lanes_on(a):
    """How many lanes on from each of its own access `a`'s tile has its elements in the slot, an index value."""
    from mlir.dialects import arith
    lanes, columns = a.layout.lanes, a.layout.columns
    if a.shift.lane is not None:
        return const_index((a.shift.lane - a.shift.low) % lanes)
    start = a.op.operands[1]
    return arith.RemUIOp(start, const_index(lanes if a.layout.rows == 1 else min(columns, lanes))).result


def _is_one_run(v):
    """Whether a lane's elements of `v` are one run from a row known here."""
    from mlir.ir import MemRefType, ShapedType
    shape = list(v.type.shape)
    strides, offset = MemRefType(v.type).get_strides_and_offset()
    return offset != ShapedType.get_dynamic_stride_or_offset() and all(
        n == 1 or mine == run for n, mine, run in list(zip(shape, strides, row_major(shape)))[1:])


def _build_buffer(a, func, shape):
    """A scratchpad buffer of `shape` that lives in the block of access `a`."""
    from mlir.ir import MemRefType
    buffer = build_a_scratchpad_alloc(func, shape, MemRefType(a.tile.type).element_type)
    allocate_in(buffer, a.op.block)
    return buffer


def _build_lane_shift(src, dst, by):
    """The conversion of `src` into `dst`, each of whose lanes takes the rows of the lane `by` lanes on, around."""
    from mlir.ir import DenseI64ArrayAttr, Operation
    axes = DenseI64ArrayAttr.get(list(range(len(dst.type.shape))))
    Operation.create(ConvertLayoutOp.OPERATION_NAME, results=[], operands=[src, dst, by],
                     attributes={"src_perm": axes, "dst_perm": axes})


def _reads_a_view(a, stores, at):
    """Whether every op that reads the tile of load `a`, or a view of it, may read the slot instead: the load is the
    tile's one writer and whole, its readers follow it in its block, and none comes after a write of the slot but one
    that writes in place. Where the slot's view is of another type than the tile, only reshapes stand between."""
    box, masked, empty = a.region()
    if not _is_alloc(a.tile) or box or masked or empty or a.repeated:
        return False
    same = a.view.type == a.tile.type
    if not same and _reshapes_of(a.tile, a.view.type) is None:
        return False
    last, readers = at[a.op], []
    for u in a.tile.uses:
        o = op_of(u.owner)
        if o == a.op:
            continue
        for r in _through_views(o.results[0]) if is_view(o) else [u]:
            reader = op_of(r.owner)
            host = get_op_in_block(reader, a.op.block)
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
    for o in [op_of(u.owner) for u in v.uses]:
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
    for u in v.uses:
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
    """Every use of the alloc `buffer` made one of `instead`; the transfer about to be erased keeps it."""
    for u in list(buffer.uses):
        o = op_of(u.owner)
        if o.name != TransferOp.OPERATION_NAME or not is_scratchpad_access(o) or u.operand_number != 2:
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


def _copy(a, held=None):
    """The region access `a` moves copied between its tile and the slot, or `held`, a buffer with the tile's elements from
    its start on, by one linalg.generic; the rest of a tile read holds the pad."""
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
        view = held or (a.view if box == a.boxes else a.build_view(box))
        src, dst = (view, tile) if a.load else (tile, view)
        of = lambda bound: const_index(bound) if isinstance(bound, int) else bound
        _build_masked_copy(src, dst, a.kept_axes, [(k, of(lo), of(hi)) for k, lo, hi in masked], pad)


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


def _build_masked_copy(src, dst, axes, masked, pad):
    """A linalg.generic that writes `src`, whose axes are `axes` of `dst`'s, into `dst` where every index of `masked`
    [(axis, low, high)] is in [low, high), and elsewhere `pad`, or what `dst` held when that is None."""
    from mlir.dialects import arith, linalg
    from mlir.ir import (
        AffineExpr, AffineMap, AffineMapAttr, ArrayAttr, DenseI32ArrayAttr, IndexType, InsertionPoint, IntegerAttr,
        IntegerType, MemRefType, Operation)
    t = MemRefType(dst.type)
    rank = len(t.shape)
    maps = [AffineMapAttr.get(AffineMap.get(rank, 0, [AffineExpr.get_dim(k) for k in ks]))
            for ks in (axes, range(rank))]
    gen = Operation.create(
        "linalg.generic", results=[], operands=[src, dst],
        attributes={"indexing_maps": ArrayAttr.get(maps),
                    "iterator_types": ArrayAttr.get([parallel_iterator()] * rank),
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
