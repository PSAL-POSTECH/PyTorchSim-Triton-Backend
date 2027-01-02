"""pytorchsim-lower-scratchpad-accesses: a transfer whose DRAM side is a scratchpad argument's slot moves nothing: a
tile read is a view of the slot, a padded one where dots alone read it, and one stored is written there by the op or
layout conversion that makes it, where no access of the slot comes between; else the tile is copied from or to that view
by a linalg.generic. A tile the slot holds in other lanes is a convert_layout's, from or to a view of the slot's lane
rounds; one whose address wraps at the lanes' count is one conversion's, which turns the view over the lanes."""
import math

from ...dialect.pytorchsim import ConvertLayoutOp, PaddedViewOp, TransferOp, effects_on, is_load, operand_number
from ...support.bank_layout import allocate_in, build_a_scratchpad_alloc, get_rows_per_lane, lane_round_pitch
from ...support.descriptor import read_delinearization
from ...support.ir_utils import (
    DOT_OPS, FUSED_DOT_OP, add_linear, const_index, const_int, funcs, get_op_in_block, indexing_maps, int_array,
    is_view, iterator_types, linear, name_of, op_of, operand_segments, parallel_iterator, producer, reassoc_groups,
    walk)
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
        if a.strides is not None:
            a.writer = _direct_writer(a, accesses, at)
            a.converted = a.writer is None
            a.writer = a.writer or _converting_writer(a, accesses, at)
    loads = [a for a in accesses if a.load]
    views = [a.strides is not None and _reads_a_view(a, stores, at) for a in loads]
    padded = [None if v or a.strides is None else _find_padded_view(a, stores, at, known) for a, v in zip(loads, views)]
    for a, reads_view, place in zip(loads, views, padded):
        if a.lane_shift:
            _turn_over_the_lanes(a, func)
        elif place is not None:
            _drop_buffer(a.tile, a.build_padded_view(*place))
        elif reads_view:
            for s in stores:
                s.tile = a.view if s.tile == a.tile else s.tile
            reshapes = _reshapes_of(a.tile, a.view.type) if a.view.type != a.tile.type else []
            _drop_buffer(a.tile, a.view)
            for o, ty in reshapes:
                o.results[0].set_type(ty)
        elif a.strides is None:
            _convert_across_lanes(a, func, known)
        else:
            _copy(a)
        a.op.erase()
    for a in stores:
        if a.strides is None:
            _convert_across_lanes(a, func, known)
        elif a.writer is None:
            _copy(a)
        elif a.converted:
            _convert_into_the_slot(a)
        else:
            _write_the_slot(a)
        a.op.erase()


class _Access:
    """One access of a slot: its tile (a memref), the region of it that moves, from `lows` to at most `ends`, and
    `view`, the slot seen as the tile without its `repeated` axes, those along which it stays on one element. `strides`
    is None where the slot holds the tile in other lanes."""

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
        self.lows = [self._get_low(a) for a in range(len(self.shape))]
        self.start, self.constant = _split_constant(op.operands[1])
        self.lane_shift = self._get_lane_shift()
        if self.lane_shift:         # the view starts at the element on lane 0 beside the tile's first
            self.constant, self.ends[0] = self.constant - self.lane_shift, self.layout.lanes
        self.empty = any(a in self.boxes or self.ends[a] == 0 for a in self.bounds)
        self.repeated = [a for a, step in enumerate(self.steps) if step == 0 and self.ends[a] > 1]
        self.strides = self._get_strides(known) if not self.empty else [0] * len(self.shape)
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

    def _get_low(self, a):
        """Where what moves along tile axis `a` starts, 0 where that or its end is known only at run time."""
        if a not in self.bounds or a in self.boxes or self.ends[a] == 0:
            return 0
        low, high = map(const_int, self.bounds[a])
        return 0 if None in (low, high) else low

    def _get_lane_shift(self):
        """How many lanes further on, around, the slot has the elements of a load whose address along axis 0 wraps at
        the lanes' count; 0 for any other access."""
        wraps, lanes = read_delinearization(self.op), self.layout.lanes
        if not wraps:
            return 0
        shift = wraps[0][0].phase if 0 in wraps else 0
        if not self.load or self.bounds or self.boxes or self.layout.columns % lanes or self.shape[0] > lanes \
                or list(wraps) != [0] or tuple(wraps[0]) != ((0, 1, lanes, shift),):
            self.refuse("whose address wraps, but not as one lane round of the slot turned over the lanes")
        return shift

    def first(self, *axes):
        """The constant past `start` of the tensor's element the tile has where what moves starts along `axes`."""
        return self.constant + sum(self.lows[a] * self.steps[a] for a in axes)

    def _get_strides(self, known):
        """The step in a lane's slot of each tile axis (ScratchpadLayout.strides), 0 for a repeated one; None where the
        slot holds the tile in other lanes."""
        first = self.first(*range(1, len(self.shape)))
        if first < 0 or not self.load and self.repeated or self.start is not None and any(
                const_int(lo) is None for lo, _ in self.bounds.values()):
            return None
        moved = [end - (low if a else 0) for a, (low, end) in enumerate(zip(self.lows, self.ends))]
        return self.strides_from(first, self.shape, self.steps, moved, known)

    def strides_from(self, first, shape, steps, ends, known):
        """ScratchpadLayout.strides of a tile of `shape` and `steps` from the element `first` past `start` on."""
        if self.start is None:
            return self.layout.strides(shape, steps, ends, first)
        return self.layout.strides(shape, steps, ends, None, math.gcd(divisor(self.start), first),
                                   self._get_last_column(known))

    def shares_a_row(self, other):
        """Whether a row of a lane may be in the tiles of both accesses of one slot: not where both start at a row known
        here, lie in the slot's lanes, and no sum of their steps takes one to the other."""
        if self.start is not None or other.start is not None or other.strides is None:
            return True
        reach = {}
        for access, sign in ((self, 1), (other, -1)):
            for a, step in enumerate(access.strides):
                low, high = access.boxes.get(a, (access.lows[a] if a else 0, access.shape[a]))
                last = (high - low - 1) // (1 if a else self.layout.lanes) * (sign if step > 0 else -sign)
                least, most = reach.get(abs(step), (0, 0))
                reach[abs(step)] = least + min(last, 0), most + max(last, 0)
        reach.pop(0, None)
        return _is_a_sum_of_steps(other.offset - self.offset, sorted(reach.items(), reverse=True))

    def refuse(self, why):
        raise ArgumentAccessRefused(f"{self.slot}, {self.layout.columns} columns by {self.layout.rows} rows over the "
                                    f"lanes, is accessed by a tile {why}: {self.op}")

    def _get_last_column(self, known):
        """The last column of its row an element that moves has, or None where that is not known: the most the start's
        column and the bounds' ends add up to. A range of each alone would put the longest run at the farthest start."""
        columns, none = self.layout.columns, ({}, 0)
        terms, constant = linear(self.op.operands[1], {}, casts=True)
        constant -= self.lane_shift
        last = {v: k for v, k in terms.items() if k % columns}, constant % columns      # the other terms pick the row
        below = highest(add_linear(none, last, -1), known)
        for a, n in enumerate(self.shape):
            n = self.layout.lanes if self.lane_shift and a == 0 else n
            end = linear(self.bounds[a][1], {}, casts=True) if a in self.bounds else ({}, n)
            last = add_linear(last, add_linear(end, ({}, 1), -1), self.steps[a] % columns)
        return None if below is None or below > 0 else highest(last, known)

    @property
    def offset(self):
        """The lane row the tile's moved part starts at, an int or an index value."""
        return self.offset_of(self.first(*range(1, len(self.shape))))

    def offset_of(self, first):
        """The lane row of the tensor's element `first` past `start`, an int or an index value."""
        from mlir.dialects import arith
        layout = self.layout
        columns, lanes, pitch = layout.columns, layout.lanes, layout.padded_rows
        if layout.rows * columns == 1:
            return 0
        if self.start is None:
            return layout.position(first)[1]
        multiple = math.gcd(divisor(self.start), first)
        start = arith.AddIOp(self.start, const_index(first)).result if first else self.start
        over = lambda op, v, n: v if n == 1 and op is not arith.RemUIOp else op(v, const_index(n)).result
        # Rows its bounds leave out may lie before the slot, whose start is then negative.
        early = any(const_int(lo) != 0 for lo, _ in self.bounds.values())
        if multiple % columns == 0:
            return over(arith.DivSIOp if early else arith.DivUIOp, start, columns)
        if layout.rows == 1:
            return over(arith.DivSIOp if early else arith.DivUIOp, start, lanes)
        row = over(arith.FloorDivSIOp if early else arith.DivUIOp, start, columns)
        column = arith.SubIOp(start, arith.MulIOp(row, const_index(columns)).result).result if early else \
            arith.RemUIOp(start, const_index(columns)).result
        rounds = over(arith.DivUIOp, column, lanes)
        return arith.AddIOp(arith.MulIOp(rounds, const_index(pitch)).result, row).result

    @property
    def view(self):
        """The slot seen as the tile, made once, beside the access."""
        if self._view is None:
            self._view = self.build_view(self.boxes)
        return self._view

    @property
    def kept_axes(self):
        return [a for a in range(len(self.shape)) if a not in self.repeated]

    def build_view(self, box):
        """The slot seen as the rectangle `box` {axis: (low, high)} of the tile; the access starts at its own boxes'."""
        from mlir.dialects import arith
        from mlir.ir import InsertionPoint, MemRefType
        slot = self.op.operands[0]
        with InsertionPoint(self.op):
            offset, kept = self.offset, self.kept_axes
            skipped = sum((box[a][0] - (self.lows[a] if a else 0)) * self.strides[a]
                          for a in kept if a in box and a not in self.boxes)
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

    def get_rows_left(self, known):
        """The rows a lane round of the slot has from `start` on, at the farthest it may be; None where `start` picks
        more than a row, or how far it may be is not known."""
        columns, rows = self.layout.columns, self.layout.padded_rows
        if self.start is None:
            return rows
        start = linear(self.start, {}, casts=True)
        last, below = highest(start, known), highest(add_linear(({}, 0), start, -1), known)
        if divisor(self.start) % columns or None in (last, below) or below > 0:
            return None
        return rows - last // columns

    def build_padded_view(self, lane_round, start, bounds, rows):
        """The slot's lane rounds from `lane_round` on, `rows` of each from the access's `start` on, as the tile with
        zeros outside `bounds`, its first element at their row `start`."""
        from mlir.dialects import arith
        from mlir.ir import InsertionPoint
        slot, offset = self.op.operands[0], lane_round * self.layout.padded_rows
        shape, pitch = [self.shape[0], rows], self.strides[0]
        with InsertionPoint(self.op):
            if self.start is not None:
                first = arith.DivUIOp(self.start, const_index(self.layout.columns)).result
                offset = arith.AddIOp(first, const_index(offset)).result if offset else first
            source = slot if list(slot.type.shape) == shape else self.build_cast(offset, shape, [pitch, 1])
            return PaddedViewOp(self.tile.type, [source], [start], self.strides[1:], bounds).result

    def region(self):
        """({axis: (low, high)} the static part of what moves, [(axis, low, high)] what is bounded at run time or along
        the lanes, whether nothing moves), both in the tile's coordinates."""
        box, masked, lanes = dict(self.boxes), [], self.layout.lanes
        unread = self.load and self.op.opview.pad is None and self.op.opview.dyn_pad is None
        if self.empty or unread:        # eliminate_unread_padding: nothing reads past the bounds of a read with no pad
            box.update({} if self.empty else {
                a: (low, self.ends[a]) for a, low in enumerate(self.lows) if a and low})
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
                box[a] = (c_lo, self.ends[a])
        if self._is_cut_short() and all(a != 0 for a, _, _ in masked):
            masked.append((0, 0, self.ends[0]))
        return box, masked, False

    def _is_cut_short(self):
        """Whether the lanes a stored tile leaves idle in its last lane round hold other elements of the tensor."""
        if self.load or not self.shape:
            return False
        low, high = self.boxes.get(0, (0, self.shape[0]))
        return self.layout.is_cut_short(high - low, self.constant % self.layout.columns)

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


def _is_a_sum_of_steps(rows, reach):
    """Whether `rows` is a sum of multiples of the steps in `reach`, [(step, (least, most multiple))], longest first."""
    if not reach:
        return rows == 0
    (step, (least, most)), rest = reach[0], reach[1:]
    low, high = (sum(s * multiples[k] for s, multiples in rest) for k in (0, 1))
    first, last = max(least, -((high - rows) // step)), min(most, (rows - low) // step)
    return any(_is_a_sum_of_steps(rows - n * step, rest) for n in range(first, last + 1))


def _split_constant(v):
    """The index value `v` as (a value, or None where `v` is known; the constant past it)."""
    constant = 0
    while name_of(producer(v)) == "arith.addi" and any(const_int(x) is not None for x in producer(v).operands):
        a, b = producer(v).operands
        v, k = (a, b) if const_int(b) is not None else (b, a)
        constant += const_int(k)
    known = const_int(v)
    return (v, constant) if known is None else (None, constant + known)


def _convert_across_lanes(a, func, known):
    """Access `a`, whose tile the slot holds in other lanes: a convert_layout for each lane round of the slot it
    reaches, between the tile and a view of that round. A bound of run time is a masked copy's, on the slot's side, and
    so are the lanes a store leaves."""
    from mlir.dialects import linalg
    from mlir.ir import InsertionPoint
    layout, lanes, axes = a.layout, a.layout.lanes, range(len(a.shape))
    spans = [(low, a.ends[k]) for k, low in enumerate(a.lows)]
    masked = [(k, lo, hi) for k, (lo, hi) in a.bounds.items() if None in (const_int(lo), const_int(hi))]
    across = [k for k in axes if spans[k][1] - spans[k][0] > 1 and a.steps[k] % layout.columns and a.steps[k] % lanes]
    if a.empty and not a.boxes:
        across = []
    elif a.boxes or a.repeated or len(across) != 1 or a.steps[across[0]] != 1 or across[0] in [k for k, *_ in masked]:
        a.refuse("whose elements lie over its lanes by no one axis of a known length, a step of one element each")
    with InsertionPoint(a.op):
        tx = a.op.opview
        padded = a.load and (tx.pad is not None or tx.dyn_pad is not None)
        if padded and (a.empty or spans != [(0, n) for n in a.shape]):
            linalg.fill(_pad_of(a), outs=[a.tile])
        for k in across:
            first, unit = a.first(*axes), divisor(a.start) if a.start is not None else 0
            if first < 0 or unit % layout.columns and (unit % lanes or layout.rows != 1 and layout.columns % lanes):
                a.refuse("that starts in a lane known only at run time")
            lane, (low, high) = first % (lanes if unit % layout.columns else layout.columns) % lanes, spans[k]
            while low < high:
                width = min(lanes - lane, high - low)
                _convert_round(a, func, known, k, first - lane, lane, {**dict(enumerate(spans)), k: (low, low + width)},
                               masked)
                first, low, lane = first + width, low + width, 0


def _convert_round(a, func, known, k, first, lane, box, masked):
    """The part `box` of access `a`'s tile, whose axis `k` lies from lane `lane` on in the slot's lane round that starts
    at the element `first`, by one convert_layout, and by a copy in each lane where `masked` or, for a store, other
    lanes of the round hold elements it leaves."""
    from mlir.ir import MemRefType
    size = {d: high - low for d, (low, high) in box.items()}
    rest = [d for d in box if d != k]
    strides = a.strides_from(first, [a.layout.lanes, *(size[d] for d in rest)], [1, *(a.steps[d] for d in rest)],
                             [lane + size[k], *(size[d] for d in rest)], known)
    if strides is None:
        a.refuse("that leaves its row of the tensor or of the slot")
    step = dict(zip([k, *rest], strides))
    held = [k, *sorted(rest, key=lambda d: -step[d])]        # as they lie in a lane, the outermost first
    ride = min(a.layout.lanes, a.layout.columns) if lane else size[k]
    shape = [ride, *(size[d] for d in held[1:])]
    end = view = a.build_cast(a.offset_of(first), shape, [step[d] for d in held])
    mask = [(held.index(d), lo, hi) for d, lo, hi in masked]
    if masked or not a.load:
        end = build_a_scratchpad_alloc(func, shape, MemRefType(a.tile.type).element_type)
        allocate_in(end, a.op.block)
    if masked and a.load:
        _build_masked_copy(view, end, range(len(shape)), mask, _pad_of(a))
    low = box[0][0]
    if lane and low:
        a.refuse("that starts past lane 0, as its elements do in the slot")
    tile = a.tile if low else _part(a.tile, box, a.shape)
    window = {} if not lane and not low else dict(
        static_offsets=[box[d][0] if low else lane if d == k else 0 for d in sorted(box)],
        static_sizes=[size[d] for d in sorted(box)], static_strides=[1] * len(box),
        into_window=bool(low) if a.load else bool(lane))
    ends = [(end, held), (tile, sorted(box))]
    (src, src_perm), (dst, dst_perm) = ends if a.load else ends[::-1]
    ConvertLayoutOp(None, src, dst, src_perm, dst_perm, **window)
    if not a.load:
        if size[k] < min(a.layout.lanes, a.layout.columns):
            mask.append((0, const_index(lane), const_index(lane + size[k])))
        _build_masked_copy(end, view, range(len(shape)), mask, None)


def _turn_over_the_lanes(a, func):
    """The tile of load `a`, whose elements the slot has `a.lane_shift` lanes further on, by one convert_layout of the
    view; of a copy of it where the tile repeats elements the view has once."""
    from mlir.ir import InsertionPoint, MemRefType
    if a.strides is None:
        a.refuse("that leaves its row of the tensor or of the slot")
    view, ty, axes = a.view, MemRefType(a.tile.type), list(range(len(a.shape)))
    if a.repeated:
        view = build_a_scratchpad_alloc(func, list(ty.shape), ty.element_type)
        allocate_in(view, a.op.block)
        with InsertionPoint(a.op):
            _build_masked_copy(a.view, view, a.kept_axes, [], None)
    with InsertionPoint(a.op):
        ConvertLayoutOp(None, view, a.tile, axes, axes, lane_shift=a.lane_shift)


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
    tile and only `a` reads it, in one block, and those rows of the slot are not accessed from there to `a`; else
    None."""
    if not _is_alloc(a.tile) or a.region()[2] or not a.fills_its_padding() or a.boxes:
        return None
    users = [u for u in a.tile.uses if op_of(u.owner) != a.op]
    if len(users) != 1:
        return None
    writer, slot = op_of(users[0].owner), users[0].operand_number
    if not _writes_unread(writer, slot, a) or writer.block != a.op.block:
        return None
    return writer if at[writer] < at[a.op] and not _is_touched_between(writer, a, accesses, at) else None


def _is_touched_between(writer, a, accesses, at):
    """Whether an access from op `writer` to store `a` may touch a row of the slot that `a` writes."""
    return any(o.slot == a.slot and o is not a and at[writer] <= at[o.op] < at[a.op] and a.shares_a_row(o)
               for o in accesses)


def _converting_writer(a, accesses, at):
    """The convert_layout that alone writes the tile store `a` takes, or the buffer that tile is without its unit axes,
    when it may write the slot what `a` moves: a region from the tile's start that is one run of a lane of its source,
    those rows of the slot not accessed from there to `a`; else None."""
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
    if _is_touched_between(convert, a, accesses, at):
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


def _writes_unread(op, k, a):
    """Whether `op` writes all of the tile it takes at operand `k` and reads none of it: a linalg op, a DMA, or a
    layout conversion into the tile of store `a` when the slot is that tile, whole and from its start."""
    if op.name == TransferOp.OPERATION_NAME:
        return is_load(op) and not is_scratchpad_access(op) and k == 2 and op.opview.subview is None
    if op.name == ConvertLayoutOp.OPERATION_NAME:
        return k == 1 and a.view.type == a.tile.type and not any(
            n in op.attributes for n in ("into_window", "static_offsets"))
    if op.name == FUSED_DOT_OP:
        return _is_elementwise_output(op, k) and lane_round_pitch(a.view.type) is not None
    if not op.name.startswith("linalg.") or "operandSegmentSizes" not in op.attributes:
        return False
    args = op.regions[0].blocks[0].arguments
    return k >= operand_segments(op)[0] and len(args) == len(op.operands) and not list(args[k].uses)


def _is_elementwise_output(op, k):
    """Whether operand `k` of the fused_dot `op` is an output that takes an element for each of the product's."""
    from mlir.ir import AffineMap, AffineMapAttr, ArrayAttr
    segments = operand_segments(op)
    first = sum(segments[:3])
    return first <= k < first + segments[3] and \
        AffineMapAttr(ArrayAttr(op.attributes["consumer_maps"])[k - first]).value == AffineMap.get_identity(2)


def _reads_a_view(a, stores, at):
    """Whether every op that reads the tile of load `a`, or a view of it, may read the slot instead: the load is the
    tile's one writer and whole, its readers follow it in its block, and none comes after a write of the slot but one
    that writes in place. Where the slot's view is of another type than the tile, only reshapes stand between, and one
    that reads each lane's elements as one run (_reads_one_run) takes it only where they are."""
    box, masked, empty = a.region()
    if not _is_alloc(a.tile) or box or masked or empty or a.repeated:
        return False
    same = a.view.type == a.tile.type
    reshapes = [] if same else _reshapes_of(a.tile, a.view.type)
    if reshapes is None:
        return False
    types = {o: ty for o, ty in reshapes}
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
                    reader.name.startswith("linalg.") or reader.name == TransferOp.OPERATION_NAME
                    or reader.name in DOT_OPS and r.operand_number < 2 and lane_round_pitch(
                        types.get(producer(reader.operands[r.operand_number]), a.view.type)) is not None) or \
                    _reads_one_run(reader, r) and get_rows_per_lane(a.view, a.layout.lanes) is None:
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


def _reads_one_run(op, use):
    """Whether `op` takes each lane's elements of its operand `use` as one run: what it reduces over the lanes, or the
    indices a transfer gathers by, one after another for the DMA."""
    if op.name == TransferOp.OPERATION_NAME:
        return op.opview.gather_indices is not None and use.operand_number == operand_number(op, "gather_indices")
    return op.name == "linalg.reduce" and 0 in int_array(op.attributes["dimensions"])


def _find_padded_view(a, stores, at, known):
    """(lane round, row in it, bounds, rows of it) that place the tile of load `a` in the slot
    (_Access.build_padded_view), when its innermost rows are consecutive ones of the slot, their place known but for the
    row a program starts at, with zeros outside its bounds, and only dots of its block read it, as their inputs, none
    after a write of the slot; else None."""
    box, masked, empty = a.region()
    if not _is_alloc(a.tile) or a.boxes or masked or empty or a.repeated or not _pads_zero(a):
        return None
    sizes, strides, rows = a.shape[1:], a.strides[1:], a.get_rows_left(known)
    innermost = next((s for n, s in reversed(list(zip(sizes, strides))) if n > 1), 1)
    if 0 in box or innermost != 1 or min(strides, default=0) < 0 or _reshapes_of(a.tile, a.tile.type) is None:
        return None
    last = at[a.op]
    for u in _through_views(a.tile):
        reader = op_of(u.owner)
        if reader == a.op:
            continue
        if reader.name not in DOT_OPS or u.operand_number != 0 or reader.block != a.op.block or \
                list(reader.operands[0].type.shape) != [a.shape[0], math.prod(sizes)]:
            return None
        last = max(last, at[reader])
    if any(s.slot == a.slot and at[a.op] < at[s.writer or s.op] <= last for s in stores):
        return None
    bounds = [box.get(k + 1, (0, n)) for k, n in enumerate(sizes)]
    lane_round, first = divmod(a.layout.position(a.first(*range(1, len(a.shape))))[1], a.layout.padded_rows)
    if rows is None or first + sum((high - 1 - low) * s for (low, high), s in zip(bounds, strides)) >= rows:
        return None
    first -= sum(low * s for (low, _), s in zip(bounds, strides))
    return lane_round, first, [v for b in bounds for v in b], rows


def _pads_zero(a):
    """Whether what the tile of load `a` holds outside its bounds is zeros."""
    from mlir.ir import IntegerAttr
    tx = a.op.opview
    return tx.dyn_pad is None and (tx.pad is None or IntegerAttr(tx.pad).value == 0)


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
        view = a.view if box == a.boxes else a.build_view(box)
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
