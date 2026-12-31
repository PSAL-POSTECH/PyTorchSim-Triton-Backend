"""pytorchsim-lower-scratchpad-accesses: a transfer whose DRAM side is a scratchpad argument's slot moves nothing: a
tile read is a view of the slot and one stored is written there by the op or layout conversion that makes it, where no
access of the slot comes between; else the tile is copied from or to that view by a linalg.generic. A tile that starts
off lane 0 or whose lanes hold other elements than the slot's is no view: convert_layouts carry its elements across,
those of parts side by side in a slot's row a part at a time."""
import functools
import math

from ...dialect.pytorchsim import ConvertLayoutOp, TransferOp, effects_on, gathers_windows, is_load, view_root
from ...support.bank_layout import allocate_in, build_a_scratchpad_alloc, is_uniform_shape
from ...support.ir_utils import (
    DOT_OPS, FUSED_DOT_OP, const_index, const_int, funcs, get_op_in_block, indexing_maps, int_array, is_memref,
    is_view, iterator_types, linear, name_of, op_of, operand_segments, parallel_iterator, producer, reassoc_groups,
    set_indexing_maps, walk)
from ...support.layout_convert import kind_of, perm_of
from ...support.liveness import affine_of, cases_of, program_ids, values_of
from ...support.passes import pass_name
from ...support.scratchpad_arguments import ArgumentAccessRefused, argument_slots, is_scratchpad_access, slot_of
from .fuse_elementwise_ops import fuse_mask_into_dot
from .materialize_layouts import divisor

NAME = pass_name(__name__)

WORD_BITS = 32

_SLT = 2

_NEVER_NEGATIVE = frozenset((
    "arith.addi", "arith.muli", "arith.divsi", "arith.minsi", "arith.index_cast", "arith.extsi"))


def run(module, grid=(), **_):
    from mlir.ir import Location
    from mlir.passmanager import PassManager
    slots = argument_slots(module)
    if slots:
        with Location.unknown():
            for func in funcs(module):
                _lower(func, slots, program_ids(func, grid))
        PassManager.parse("builtin.module(func.func(canonicalize,cse))").run(module.operation)
    return module


def _lower(func, layouts, known):
    for o in [o for o in walk(func.operation) if o.name == TransferOp.OPERATION_NAME and is_scratchpad_access(o)]:
        _split_side_by_side(o, layouts[slot_of(o.operands[0])], known)
    accesses = [_Access(o, layouts, known) for o in walk(func.operation)
                if o.name == TransferOp.OPERATION_NAME and is_scratchpad_access(o)]
    at = {o: n for n, o in enumerate(walk(func.operation))}
    for a in [a for a in accesses if a.load]:
        store = _get_store_back(a, accesses, at)
        if store is not None:
            _drop_buffer(a.tile, a.view)
            for o in (a, store):
                o.op.erase()
                accesses.remove(o)
            at = {o: n for n, o in enumerate(walk(func.operation))}
    stores = [a for a in accesses if not a.load]
    for a in stores:
        if a.turned or a.starts_off_lane_0 or a.starts_in_any_lane:
            continue
        a.writer = _direct_writer(a, accesses, at)
        a.converted = a.writer is None
        a.writer = a.writer or _converting_writer(a, accesses, at)
    loads = []
    for a in accesses:
        if not a.load:
            continue
        if a.region()[2]:
            _copy(a)
        elif a.turned and a.starts_in_any_lane and a.start != 0 and not a.takes_rounds:
            a._view = _build_round_across(a, func)
            _copy(a)
        elif a.turned:
            _turn(a, func)
        elif a.starts_off_lane_0:
            _convert_across_lanes(a, func)
        elif a.starts_in_any_lane:
            a._view = _build_turned_round(a, func)
            _copy(a)
        else:
            loads.append(a)
            continue
        a.op.erase()
    views = [_reads_a_view(a, stores, at) for a in loads]
    for a, reads_view in zip(loads, views):
        if reads_view:
            for s in stores:
                s.tile = a.view if s.tile == a.tile else s.tile
            if a.region()[1]:
                _mask_the_readers(a)
            reshapes = _reshapes_of(a, a.tile, a.view.type) if a.view.type != a.tile.type else []
            for u in list(a.tile.uses):
                if _runs_of_a_dots_rows(a, op_of(u.owner)):
                    _read_runs(a, op_of(u.owner))
            _drop_buffer(a.tile, a.view)
            for o, ty in reshapes:
                o.results[0].set_type(ty)
        else:
            _copy(a)
        a.op.erase()
    for a in stores:
        if a.turned:
            _turn(a, func)
        elif a.starts_off_lane_0:
            _convert_across_lanes(a, func)
        elif a.starts_in_any_lane:
            _store_turned_round(a, func)
        elif a.writer is None:
            _copy(a)
        elif a.converted:
            _convert_into_the_slot(a)
        else:
            _write_the_slot(a, stores)
        a.op.erase()


def _split_side_by_side(op, layout, known):
    """Transfer `op` made one for each part of a slot's row, where the lane axis walks the row's elements and another
    axis steps no multiple of the lanes: parts 80 wide side by side in a row start at lane 0, 80, 32 and so on."""
    from mlir.dialects import arith, memref
    from mlir.ir import InsertionPoint
    tx, tile, first = op.opview, op.operands[2], const_int(op.operands[1])
    shape, steps, row = list(tile.type.shape), list(int_array(tx.dram_strides)), min(layout.lanes, layout.columns)
    bounded = list(int_array(tx.bounded_dims)) if tx.bounded_dims is not None else []
    k = next((k for k in range(1, len(shape)) if shape[k] != 1 and steps[k] % layout.columns
              and steps[k] % layout.lanes), None)
    if k is None or k in bounded or shape[0] == 1 or steps[0] != 1 or tx.subview is not None or layout.step != 1:
        return
    width = max(values_of(list(tx.bounds)[2 * bounded.index(0) + 1], known) or [shape[0]]) if 0 in bounded else shape[0]
    run = steps[k] * shape[k]
    if steps[k] < min(width, shape[0]) or steps[k] == shape[0] and (run == row or is_load(op) and run < row):
        return
    with InsertionPoint(op):
        for i in range(shape[k]):
            part, at = op_of(op.clone()), i * steps[k]
            view = part.operands[2] = memref.subview(
                tile, [i if a == k else 0 for a in range(len(shape))],
                [1 if a == k else n for a, n in enumerate(shape)], [1] * len(shape))
            if i:
                part.operands[1] = const_index(first + at) if first is not None else \
                    arith.AddIOp(op.operands[1], const_index(at)).result
            part.move_after(producer(part.operands[1] if i else view))
            _split_side_by_side(part, layout, known)
    op.erase()


class _Access:
    """One access of a slot: its tile (a memref), the region of it that moves, and `view`, the slot seen as the tile."""

    def __init__(self, op, layouts, known):
        self.op, self.load, self.known = op, is_load(op), known
        self.slot, self.tile = slot_of(op.operands[0]), op.operands[2]
        self.layout, self.writer, self.converted = layouts[self.slot], None, False
        self.keeps_a_part = self.takes_rounds = False
        tx = op.opview
        self.shape = list(self.tile.type.shape)
        self.steps = list(int_array(tx.dram_strides))
        boxes = [list(int_array(b)) for b in tx.subview] if tx.subview is not None else [[]] * len(self.shape)
        self.boxes = {a: tuple(b) for a, b in enumerate(boxes) if b}
        dims, bounds = list(int_array(tx.bounded_dims)) if tx.bounded_dims is not None else [], list(tx.bounds)
        self.bounds = {a: (bounds[2 * i], bounds[2 * i + 1]) for i, a in enumerate(dims)}
        self._part_the_rows_of_an_axis()
        self._store_a_repeated_row_once()
        self._load_a_repeated_row_once()
        self.skipped = self._cut_to_its_bounds()
        self.bounds = {a: b for a, b in self.bounds.items() if not self._holds(b, self.shape[a])}
        self._cut_at_dimensions()
        self.memory_steps = self.steps
        self.steps = [self._slot_step(a) for a in range(len(self.shape))]
        self.first = self._first()
        self._start_at_the_first_row()
        self.across, self.strides = self._strides()
        self.in_every_lane = is_uniform_shape(self.shape)
        self.turned = bool(self.across) if self.in_every_lane else self.across != [0]
        self._check_turned()
        self.start, self.column = self._start()
        self._stop_at_the_last_round()
        self._stop_at_the_last_row()
        self._view = None

    def refuse(self, why):
        raise ArgumentAccessRefused(f"{self.slot}, {self.layout.columns} columns by {self.layout.rows} rows over the "
                                    f"lanes, is accessed by a tile {why}: {self.op}")

    def _part_the_rows_of_an_axis(self):
        """Makes two axes, rows of the slot and the steps in one, of a tile axis that runs over several. One whose rows
        another axis steps over in less, or that nothing shows to end with a row, is a block padded past its row."""
        from mlir.ir import InsertionPoint
        for a in reversed(range(1, len(self.shape))):
            step, n = self.steps[a], self.shape[a]
            others = [s for k, (s, m) in enumerate(zip(self.steps, self.shape)) if k != a and m > 1 and s >= step]
            whole = step * n == self.layout.rows * self.layout.columns
            if a in self.boxes or a in self.bounds or not self.layout.runs_over_rows(step, n) or \
                    not (min(others) >= step * n if others else whole):
                continue
            inner = self.layout.columns // step
            with InsertionPoint(self.op):
                self.tile = _expand(self.tile, a, inner)
            self.shape[a:a + 1] = [n // inner, inner]
            self.steps[a:a + 1] = [self.layout.columns, step]
            self.boxes, self.bounds = ({k + (k > a): v for k, v in of.items()} for of in (self.boxes, self.bounds))

    def _store_a_repeated_row_once(self):
        """Cuts the tile of a store to one row of each axis that steps no element, as a block longer than an axis of one
        has: the rows are one element of the slot, and the bounds start at the first."""
        from mlir.ir import InsertionPoint
        again = [] if self.load else [k for k, n in enumerate(self.shape) if k and n != 1 and self.steps[k] == 0]
        for k in again:
            if k in self.boxes or k in self.bounds and const_int(self.bounds[k][0]) != 0:
                self.refuse(f"whose axis {k} steps 0 elements and does not start at its first")
        if again:
            with InsertionPoint(self.op):
                self.tile = _part(self.tile, {k: (0, 1) for k in again}, self.shape)
            self.shape = [1 if k in again else n for k, n in enumerate(self.shape)]

    def _load_a_repeated_row_once(self):
        """Makes the tile of a load one row of each axis that steps no element, as an axis the tensor is broadcast
        along has, one that every lane holds where that is the lane axis, and repeats the rows into the tile it had,
        the pad past that axis's bounds."""
        from mlir.dialects import memref
        from mlir.ir import InsertionPoint, MemRefType
        again = [k for k, n in enumerate(self.shape) if n != 1 and self.steps[k] == 0] if self.load else []
        if not again:
            return
        if any(k in self.boxes for k in again):
            self.refuse(f"of which a part of the axes {again}, that step 0 elements, moves")
        tile, bounds = self.tile, [(k, *self.bounds.pop(k)) for k in again if k in self.bounds]
        self.shape = [1 if k in again else n for k, n in enumerate(self.shape)]
        ty, entry = MemRefType(tile.type), self.op.block
        while op_of(entry.owner).name != "func.func":
            entry = op_of(entry.owner).block
        with InsertionPoint.at_block_begin(entry):
            self.tile = memref.AllocOp(MemRefType.get(self.shape, ty.element_type, None, ty.memory_space), [], [],
                                       alignment=64).result
        with InsertionPoint.after(self.op):
            _build_masked_copy(self.tile, tile, bounds, _pad_of(self) if bounds else None, {}, again)

    def _cut_to_its_bounds(self):
        """Cuts the tile of a load that may start before the tensor, as the later parts of a concatenation do, to the
        rows its bounds leave, and one whose axis runs across the lanes to the elements they, or the end of a tensor
        of one row, leave of it, and fills what is out of bounds with the pad."""
        from mlir.dialects import linalg
        from mlir.ir import InsertionPoint
        if not self.load or self.boxes:
            return 0
        first, columns = const_int(self.op.operands[1]), self.layout.columns
        before = min(values_of(self.op.operands[1], self.known) or [0]) < 0
        across = {k for k, step in enumerate(self.steps) if self.layout.step == 1 and step % self.layout.columns
                  and step % self.layout.lanes}
        box = {k: (const_int(lo), const_int(hi)) for k, (lo, hi) in self.bounds.items() if k}
        box = {k: (lo, min(hi, self.shape[k])) for k, (lo, hi) in box.items() if None not in (lo, hi)
               and 0 <= lo < min(hi, self.shape[k]) and (before and lo or k in across)}
        filled = bool(box)
        if self.layout.rows == 1 and first is not None and 0 <= first < columns:
            box.update({k: (0, -(-(columns - first) // self.steps[k])) for k in across - self.bounds.keys() - {0}
                        if first + (self.shape[k] - 1) * self.steps[k] >= columns})
        if not box:
            return 0
        with InsertionPoint(self.op):
            if filled:
                linalg.fill(_pad_of(self), outs=[self.tile])
            self.tile = _part(self.tile, box, self.shape)
        self.shape = [box[k][1] - box[k][0] if k in box else n for k, n in enumerate(self.shape)]
        self.bounds = {k: b for k, b in self.bounds.items() if k not in box}
        return sum(lo * self.steps[k] for k, (lo, _) in box.items())

    def _cut_at_dimensions(self):
        """Sees the tile with each whole axis that goes through several dimensions of the slot as an axis for each: the
        lane axis where the innermost of them is the lanes, its lane rounds the others."""
        from mlir.dialects import memref
        from mlir.ir import InsertionPoint, MemRefType
        from .merge_dot_rows import reassociation

        def cut(k, n, step):
            if k in self.boxes or k in self.bounds or self.layout.is_in_a_dimension(step, n):
                return [(n, step)]
            inner, *outer = self.layout.at_dimensions(n, step)
            return outer[::-1] + [inner] if k else [inner, *outer[::-1]] if inner[0] == self.layout.lanes else [(n, step)]
        axes = [cut(k, n, step) for k, (n, step) in enumerate(zip(self.shape, self.steps))]
        if all(len(cut) == 1 for cut in axes):
            return
        at = [sum(map(len, axes[:k])) for k in range(len(axes) + 1)]
        self.boxes, self.bounds = ({at[k]: v for k, v in of.items()} for of in (self.boxes, self.bounds))
        self.shape, self.steps = (list(x) for x in zip(*(part for cut in axes for part in cut)))
        ty = MemRefType(self.tile.type)
        with InsertionPoint(self.op):
            self.tile = memref.ExpandShapeOp(
                MemRefType.get(self.shape, ty.element_type, None, ty.memory_space), self.tile,
                reassociation([list(range(at[k], at[k + 1])) for k in range(len(axes))]), [], self.shape).result

    def _holds(self, bounds, n):
        """Whether `bounds` (low, high), wherever the loops and the launch stand, take in every index below `n`."""
        return const_int(bounds[0]) == 0 and min(values_of(bounds[1], self.known) or [0]) >= n

    def _end(self, a):
        """The end of the elements of tile axis `a` that move: its box's, or the largest its bounds take, else its
        own."""
        if a in self.boxes:
            return self.boxes[a][1]
        n = self.shape[a]
        return min(n, max(values_of(self.bounds[a][1], self.known) or [n])) if a in self.bounds else n

    def _slot_step(self, a):
        """The step of tile axis `a` in the order of the slot's elements, refused for one whose part that moves leaves
        the dimension it starts in; for an axis whose first element alone moves, a step in a lane."""
        step, end = self.steps[a], self._end(a)
        if self.layout.in_memory_order:
            return step
        if not self.layout.is_in_a_dimension(step, end):
            self.refuse(f"whose axis {a} steps {step} over {end} elements, past a dimension of the tensor")
        return self.layout.element(step) if end > 1 else self.layout.columns

    def _first(self):
        """The tile's first element in the order of the slot's elements, an int or an index value: one known at run time
        is refused where the slot orders the elements otherwise and it may be off lane 0, but in the first row of the
        slot, whose elements lie a step of the lanes' dimension apart."""
        from mlir.dialects import arith
        from mlir.ir import InsertionPoint
        first, at = self.op.operands[1], self.layout
        if self.skipped:
            terms, constant = _terms_of(first)
            with InsertionPoint(self.op):
                at_0 = [] if terms and constant + self.skipped == 0 else [const_index(constant + self.skipped)]
                first = functools.reduce(lambda a, b: arith.AddIOp(a, b).result, terms + at_0)
        if at.in_memory_order:
            return first
        if const_int(first) is None and divisor(first) % (at.columns * at.step) == 0:
            with InsertionPoint(self.op):
                row = arith.MulIOp(arith.DivUIOp(first, const_index(at.columns * at.step)).result, const_index(at.step))
                return arith.MulIOp(self._slot_row(row.result), const_index(at.columns)).result
        starts = values_of(first, self.known) or [-1]
        in_the_first_row = at.rows == at.step or 0 <= min(starts) and max(starts) < at.columns * at.step
        if const_int(first) is None and in_the_first_row and all(const_int(lo) == 0 for lo, _ in self.bounds.values()):
            terms, constant = _terms_of(first)
            steps, inside = [t for t in terms if divisor(t) % at.step == 0], [t for t in terms if divisor(t) % at.step]
            with InsertionPoint(self.op):
                of = lambda vs, c: functools.reduce(lambda a, b: arith.AddIOp(a, b).result,
                                                    vs + ([const_index(c)] if c or not vs else []))
                column, row = of(steps, constant - constant % at.step), of(inside, constant % at.step)
                rows = values_of(row, self.known) or [-1]
                if 0 <= min(rows) and max(rows) < at.step:
                    column = arith.DivUIOp(column, const_index(at.step)).result
                    if rows == {0}:
                        return column
                    return arith.AddIOp(
                        column, arith.MulIOp(self._slot_row(row), const_index(at.columns)).result).result
        if const_int(first) is None and self._starts_at_lane_0(first):
            with InsertionPoint(self.op):
                whole = const_index(at.columns * at.step)
                outer, inside = (op(first, whole).result for op in (arith.DivUIOp, arith.RemUIOp))
                row = arith.AddIOp(arith.MulIOp(outer, const_index(at.step)).result,
                                   arith.RemUIOp(inside, const_index(at.step)).result).result
                lane_round = arith.DivUIOp(inside, const_index(at.step * at.lanes)).result
                return arith.AddIOp(arith.MulIOp(self._slot_row(row), const_index(at.columns)).result,
                                    arith.MulIOp(lane_round, const_index(at.lanes)).result).result
        if const_int(first) is None or const_int(first) < 0:
            self.refuse("whose first element may be in any lane")
        return at.element(const_int(first))

    def _slot_row(self, row):
        """ScratchpadLayout.row of `row`, an index value."""
        from mlir.dialects import arith
        at = self.layout
        if at.inner_step == 1:
            return row
        run, inner = const_index(at.run_rows * at.inner_step), const_index(at.inner_step)
        before = arith.MulIOp(arith.DivUIOp(row, run).result, inner).result
        before = arith.AddIOp(before, arith.RemUIOp(row, inner).result).result
        within = arith.DivUIOp(arith.RemUIOp(row, run).result, inner).result
        return arith.AddIOp(arith.MulIOp(before, const_index(at.run_rows)).result, within).result

    def _starts_at_lane_0(self, first):
        """Whether every value of `first` is an element of lane 0, and what moves from it, to the ends the bounds have
        there, ends within the lanes' dimension and, along the ones inside that, before its next index, or in the rows'
        padding where no dimension lies outside."""
        at, moving = self.layout, [a for a in self.bounds if a not in self.boxes]
        depth = at.padded_rows if at.rows == at.step and at.inner_step == 1 else at.step
        cases = cases_of([first, *(self.bounds[a][1] for a in moving)], self.known)
        if cases is None:
            moving, cases = [], cases_of([first], self.known)

        def is_inside(v, *highs):
            last = {a: self._end(a) - 1 for a in range(len(self.shape))}
            last.update((a, min(self.shape[a], high) - 1) for a, high in zip(moving, highs))
            if min(last.values()) < 0:
                return True
            ends = [(step, last[a]) for a, step in enumerate(self.memory_steps)]
            rows = sum(step * n for step, n in ends if step < at.step)
            columns = sum(step // at.step * n for step, n in ends if at.step <= step < at.step * at.columns)
            column = v // at.step % at.columns
            return v >= 0 and column % at.lanes == 0 and v % at.step + rows < depth and column + columns < at.columns

        return bool(cases) and all(is_inside(*case) for case in cases)

    def _strides(self):
        """The tile axes that run across the slot's lanes, and the step in a lane's slot of each tile axis: the lane
        axis's is a lane round's, a unit axis's what a contiguous tile has there, another's across the lanes 0. A lane
        axis of a tile of whole rows may end with the last lane round, past the columns, where nothing reads it."""
        columns, lanes, pitch = self.layout.columns, self.layout.lanes, self.layout.padded_rows
        across, out, run = [], [], 1
        for a in reversed(range(len(self.shape))):
            n, step = self.shape[a], self.steps[a]
            if n == 1:
                stride = run
            elif a == 0 and step == 1:
                end = max(values_of(self.bounds[a][1], self.known) or [n]) if a in self.bounds else n
                by_rows = any(m != 1 and by and by % columns == 0 for m, by in zip(self.shape[1:], self.steps[1:]))
                held = -(-columns // lanes) * lanes if by_rows else columns
                if self.layout.rows != 1 and lanes < columns and held < min(n, end) or columns < lanes < min(n, end):
                    self.refuse(f"whose lane axis steps {step} over {n} elements")
                stride = self.layout.rows_per_lane if n <= lanes else 1 if columns == lanes else pitch
                across.insert(0, a)
            elif step % columns == 0:
                stride = step // columns
            elif step % lanes == 0 and step < columns:
                stride = step // lanes * pitch
            else:
                stride = 0
                across.insert(0, a)
            out.insert(0, stride)
            run = stride * n
        if is_uniform_shape(self.shape) and columns != 1 and not across and not self.load:
            self.refuse("that one lane holds")
        return across, out

    def _check_turned(self):
        """Refuses a turned tile whose axes across the lanes are no run of a row from its first lane on, or, of a load
        of a slot of one row, of whole lane rounds; one that moves a part of itself, but for a store bounded along
        other axes, and one stored that leaves lanes of a row."""
        if not self.turned:
            return
        width, whole = 1, min(self.layout.lanes, self.layout.columns)
        for a in sorted(self.across, key=lambda a: self.steps[a]):
            if self.steps[a] != width:
                self.refuse(f"whose axis {a} steps {self.steps[a]} elements, across the lanes")
            width *= self.shape[a]
        self.takes_rounds = self.load and self.layout.rows == 1 and whole < width <= self.layout.columns and \
            width % whole == 0 and divisor(self.first) % whole == 0
        if width > whole and not self.takes_rounds or not self.load and width != whole or self.boxes or \
                self.bounds and (self.load or any(k in self.across for k in self.bounds)):
            self.refuse(f"that takes {width} elements of a row, other than its lanes hold them, or a part of itself")

    def _start(self):
        """The tile's first element as (a multiple of the lanes, an int or an index value; the constant past it)."""
        from mlir.dialects import arith
        from mlir.ir import InsertionPoint
        terms, constant = _terms_of(self.first)
        if not terms:
            return 0, constant
        if not constant or math.gcd(*map(divisor, terms)) % self.layout.lanes:
            return self.first, 0
        with InsertionPoint(self.op):
            return functools.reduce(lambda a, b: arith.AddIOp(a, b).result, reversed(terms)), constant

    def _stop_at_the_last_round(self):
        """Boxes a tile with no bounds along the lane rounds of a row, whose elements past the tensor's nothing reads,
        to the rounds the slot has."""
        columns, lanes = self.layout.columns, self.layout.lanes
        if self.column % columns or self.start != 0 and divisor(self.start) % columns or columns <= lanes:
            return
        for a, (n, step) in enumerate(zip(self.shape, self.steps)):
            end = -(-columns // lanes) * lanes // step if a == 0 and step == 1 or \
                step and step % lanes == 0 and step < columns else n
            if end < n and a not in self.boxes and a not in self.bounds:
                self.boxes[a] = 0, end

    @property
    def starts_off_lane_0(self):
        """Whether the slot has the first element that moves in another lane than the tile."""
        columns, lanes = self.layout.columns, self.layout.lanes
        low = const_int(self.bounds[0][0]) or 0 if 0 in self.bounds and 0 not in self.boxes else 0
        whole_rows = self.start == 0 or divisor(self.start) % columns == 0
        column = (self.column + low) % columns if whole_rows else self.column + low
        return not self.in_every_lane and (column - low) % lanes != 0

    @property
    def leaves_lanes(self):
        """Whether lanes that hold a part of the slot's row are none of the tile's: a store leaves them as they are."""
        return not self.turned and self.shape[0] < min(self.layout.lanes, self.layout.columns)

    @property
    def starts_in_any_lane(self):
        """Whether the tile may start at any lane of the slot, or every lane holds what one lane of the slot does."""
        held = min(self.layout.lanes, self.layout.columns)
        return held != 1 and (self.in_every_lane or self.start != 0 and divisor(self.start) % held != 0
                              and not self._is_in_lane_0(self.start))

    def _is_in_lane_0(self, start):
        """Whether the tensor's element `start` is in lane 0 at every value the loops and the launch give it."""
        known = values_of(start, self.known)
        return known is not None and all(v % self.layout.columns % self.layout.lanes == 0 for v in known)

    @property
    def offset(self):
        """The lane row the tile starts at, an int or an index value; refused when it may start off lane 0. A tile
        whose mask leaves nothing of it may start past the tensor, and starts at its first row instead: a view of it
        is read."""
        from mlir.dialects import arith
        start = self.first
        first = const_int(start)
        if first is not None and first < 0 or first is None and any(const_int(lo) != 0 for lo, _ in self.bounds.values()) \
                and min(values_of(start, self.known) or [-1]) < 0 and not _is_never_negative(start):
            starts = first is None and self.load and values_of(start, self.known)
            if not starts:
                self.refuse("that may start before the tensor")
            before = -(min(starts) // self.layout.columns)
            return _add(self.offset_of(_add(start, before * self.layout.columns)), -before)
        row, end = self.offset_of(start), self.layout.rows * self.layout.columns
        if first is not None or not self.bounds or max(values_of(start, self.known) or [end]) < end:
            return row
        inside = arith.CmpIOp(arith.CmpIPredicate.ult, start, const_index(end)).result
        return arith.SelectOp(inside, row, const_index(0)).result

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
        if (step % lanes or columns % lanes and self.layout.rows != 1) and not self._is_in_lane_0(start):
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
            offset = _simplified(self.offset, self.known)
            if offset == 0 and slot.type == self.tile.type:
                return slot
            shape = [hi - lo for lo, hi in (self.boxes.get(a, (0, n)) for a, n in enumerate(self.shape))]
            packed = MemRefType(self.tile.type)
            ty = packed if offset == 0 and not self.boxes and list(packed.shape) == shape \
                and packed.get_strides_and_offset() == (self.strides, 0) else None
            return self.build_cast(offset, shape, self.strides, ty)

    def build_cast(self, offset, shape, strides, ty=None):
        """The slot from lane row `offset` as a memref of `shape` and `strides`, of type `ty` where one is given."""
        return _cast(self.op.operands[0], _simplified(offset, self.known), shape, strides, ty)

    def _start_at_the_first_row(self):
        """Cuts a tile read that starts before the tensor to what its bounds leave from their first index on, as a
        convolution's padding has it, and fills what is cut with the pad."""
        from mlir.dialects import arith, linalg
        from mlir.ir import InsertionPoint
        taken = values_of(self.first, self.known) if const_int(self.first) is None else [const_int(self.first)]
        if not self.load or taken is None or len(set(taken)) != 1 or min(taken) >= 0:
            return
        first = min(taken)
        for a, (low, high) in self.bounds.items():
            low, end = const_int(low), const_int(high)
            if a == 0 or a in self.boxes or not low or not 0 < low < self.shape[a]:
                continue
            with InsertionPoint(self.op):
                linalg.fill(_pad_of(self), outs=[_part(self.tile, {a: (0, low)}, self.shape)])
                self.tile = _part(self.tile, {a: (low, self.shape[a])}, self.shape)
                self.bounds[a] = const_index(0), const_index(end - low) if end is not None else \
                    arith.SubIOp(high, const_index(low)).result
            self.shape[a] -= low
            first += low * self.steps[a]
        self.first = first

    def _stop_at_the_last_row(self):
        """Cuts a tile bounded at run time along the slot's rows to those the slot has from the first the tile may start
        at, and fills what is cut of one read with the pad: the bound masks those rows, but a copy reads them."""
        from mlir.dialects import linalg
        from mlir.ir import InsertionPoint
        columns = self.layout.columns
        for a, (_, high) in self.bounds.items():
            step = self.steps[a] // columns
            if a == 0 or a in self.boxes or const_int(high) is not None or not step or self.steps[a] % columns:
                continue
            first = self.column // columns if self.start == 0 else 0
            rows = -(-(self.layout.rows - first) // step)
            if not 0 < rows < self.shape[a]:
                continue
            with InsertionPoint(self.op):
                if self.load:
                    linalg.fill(_pad_of(self), outs=[_part(self.tile, {a: (rows, self.shape[a])}, self.shape)])
                self.tile = _part(self.tile, {a: (0, rows)}, self.shape)
            self.shape[a] = rows

    def extent(self, box):
        """{axis: (low, high)} of what moves of the tile, the part `box` of it, the lane axis counted in lane rounds."""
        ends = {k: box.get(k, (0, hi - lo)) for k, (lo, hi) in
                ((k, self.boxes.get(k, (0, n))) for k, n in enumerate(self.shape))}
        return {**ends, 0: (0, -(-ends[0][1] // self.layout.lanes))} if ends else ends

    def in_bounds(self, box):
        """Whether the part `box` of the tile is in the slot's bounds wherever the loops and the launch are known to put
        it, as one at an offset of no known values is taken to be."""
        from mlir.ir import InsertionPoint
        with InsertionPoint(self.op):
            row = self.offset
        last = sum((hi - 1) * self.strides[k] for k, (_, hi) in self.extent(box).items())
        rows = [row] if isinstance(row, int) else values_of(row, self.known) or []
        return all(0 <= r and r + last < self.layout.rows_per_lane for r in rows)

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
        """Whether what the tile holds past the bounds of a store lies in the slot's padding, wherever the loops and the
        launch stand: each bound starts at 0 and ends with the tensor's rows, columns or lane rounds."""
        starts = values_of(self.first, self.known)
        for a, (lo, hi) in self.bounds.items():
            ends = values_of(hi, self.known)
            if const_int(lo) != 0 or not ends or not starts or min(starts) < 0:
                return False
            if not all(self._ends_in_padding(a, *divmod(first, self.layout.columns), end) for first in starts for end in ends):
                return False
        return True

    def _ends_in_padding(self, a, row, column, end):
        """Whether the elements of axis `a` from `end` on, of a tile that starts at `row` and `column`, are padding."""
        n, step = self.shape[a], self.steps[a]
        if end >= n:
            return True
        if step % self.layout.columns == 0:
            step //= self.layout.columns
            return self.layout.rows != 1 and row + end * step == self.layout.rows and \
                row + (n - 1) * step < self.layout.padded_rows
        return (self.layout.rows == 1 or a == 0) and column + end * step >= self.layout.columns and \
            (column + n * step - 1) // self.layout.lanes < self.layout.rows_per_lane // self.layout.padded_rows


def _terms_of(v):
    """(the values, none a sum or a constant, that `v`, an int or an index value, is the sum of; the constant left)."""
    left, terms, constant = [v], [], 0
    while left:
        term = left.pop()
        if const_int(term) is not None:
            constant += const_int(term)
        elif name_of(producer(term)) == "arith.addi":
            left += producer(term).operands
        else:
            terms.append(term)
    return terms, constant


def _simplified(offset, known):
    """`offset`, an int or an index value, without the divisions that made it where it is a sum of multiples of the loop
    variables and program ids: offsets a constant apart are then seen to be, and share a base."""
    from mlir.dialects import arith
    from mlir.ir import IndexType
    form = affine_of(offset, known) if const_int(offset) is None else None
    if form is None:
        return offset
    index = lambda v: v if isinstance(v.type, IndexType) else arith.IndexCastOp(IndexType.get(), v).result
    terms = [arith.MulIOp(index(v), const_index(k)).result for v, k in form[0].items()]
    return _add(functools.reduce(lambda a, b: arith.AddIOp(a, b).result, terms), form[1]) if terms else form[1]


def _cast(v, offset, shape, strides, ty=None):
    """The buffer `v` from lane row `offset`, an int or an index value, as a memref of `shape` and `strides`, of type
    `ty` where one is given."""
    from mlir.dialects import memref
    from mlir.ir import MemRefType, ShapedType, StridedLayoutAttr
    of, static = MemRefType(v.type), isinstance(offset, int)
    at = offset if static else ShapedType.get_dynamic_stride_or_offset()
    ty = ty or MemRefType.get(shape, of.element_type, StridedLayoutAttr.get(at, strides), of.memory_space)
    return memref.ReinterpretCastOp(ty, v, [] if static else [offset], [], [], [at], shape, strides).result


def _expand(v, a, inner):
    """The memref `v` with its axis `a` as two, the last `inner` long."""
    from mlir.dialects import memref
    from mlir.ir import MemRefType, StridedLayoutAttr
    ty = MemRefType(v.type)
    (strides, offset), shape = ty.get_strides_and_offset(), list(ty.shape)
    layout = None if ty.layout == MemRefType.get(shape, ty.element_type, None, ty.memory_space).layout else \
        StridedLayoutAttr.get(offset, strides[:a] + [strides[a] * inner] + strides[a:])
    shape[a:a + 1] = [shape[a] // inner, inner]
    groups = [[k + (k > a)] if k != a else [a, a + 1] for k in range(len(strides))]
    return memref.ExpandShapeOp(MemRefType.get(shape, ty.element_type, layout, ty.memory_space), v, groups, [],
                                shape).result


def _turn(a, func):
    """The elements turned access `a` moves carried between the slot and its tile, or where conversions carry a tile of
    their own, by one convert_layout; those of a store with bounds to a buffer, copied from there within them."""
    from mlir.dialects import memref
    from mlir.ir import InsertionPoint, MemRefType
    across = sorted(a.across, key=lambda k: -a.steps[k])
    rest = sorted((k for k in range(len(a.shape)) if k not in across), key=lambda k: -a.strides[k])
    width = math.prod(a.shape[k] for k in across)
    with InsertionPoint(a.op):
        slot = a.build_cast(a.offset, [width, *(a.shape[k] for k in rest)],
                            [a.layout.padded_rows if a.takes_rounds else a.layout.rows_per_lane,
                             *(a.strides[k] if a.shape[k] != 1 else 1 for k in rest)])
        held = [(rest + across).index(k) for k in range(len(a.shape))]
        box, masked, empty = a.region()
        if empty:
            return
        whole, shape, of = slot, [width, *(a.shape[k] for k in rest)], MemRefType(a.tile.type)
        if a.bounds:
            with InsertionPoint.at_block_begin(func.regions[0].blocks[0]):
                whole = memref.AllocOp(MemRefType.get(shape, of.element_type, None, of.memory_space), [], []).result
        ends = [(whole, [len(rest), *range(len(rest))]), _past_conversions(a, held)]
        (src, src_perm), (dst, dst_perm) = ends if a.load else ends[::-1]
        ConvertLayoutOp(None, src, dst, src_perm, dst_perm)
        if a.bounds:
            box = {1 + rest.index(k): part for k, part in box.items()}
            masked = [(1 + rest.index(k), low, high) for k, low, high in masked]
            strides = [0, *(a.strides[k] for k in rest)]
            whole_box = {0: (0, 1), **{k: box.get(k, (0, n)) for k, n in enumerate(shape) if k}}
            parts = _parts_within_a_mask(a, a.offset, whole_box, strides, masked)
            if parts is None:
                a.refuse("stored with bounds that do not say where its slot ends")
            for part, row in parts:
                rows = {k: v for k, v in part.items() if k}
                into = a.build_cast(row, [width, *(hi - lo for lo, hi in rows.values())],
                                    [a.layout.rows_per_lane, *strides[1:]])
                _build_masked_copy(_part(whole, rows, shape), into, masked, None, {k: lo for k, (lo, _) in rows.items()})


def _past_conversions(a, perm):
    """The buffer that the one convert_layout, and the one past it, that alone take the tile of load `a`, or alone make
    that of store `a`, carry it to or from, and its perm where the tile's is `perm`; those conversions go."""
    tile, near, far = a.tile, 0 if a.load else 1, 1 if a.load else 0
    while _is_alloc(tile):
        users = [op_of(u.owner) for u in tile.uses if op_of(u.owner) != a.op]
        convert = users[0] if len(users) == 1 else None
        if convert is None or convert.name != ConvertLayoutOp.OPERATION_NAME or convert.operands[near] != tile or \
                convert.block != a.op.block or any(n in convert.attributes for n in ("static_offsets", "added_dims")):
            break
        first, last = (a.op, convert) if a.load else (convert, a.op)
        there = convert.operands[far]
        if not first.is_before_in_block(last) or any(
                view_root(v) == view_root(there) for o in map(op_of, a.op.block.operations)
                if first.is_before_in_block(o) and o.is_before_in_block(last) and not is_view(o)
                for held in walk(o) for v in held.operands if is_memref(v)) or \
                a.load and producer(there) is not None and not _is_before(producer(there), a.op):
            break
        perms = [perm_of(convert, n) for n in ("src_perm", "dst_perm")]
        shapes = [list(v.type.shape) for v in convert.operands]
        kept = [[k for k in sorted(range(len(shape)), key=p.__getitem__) if shape[k] != 1]
                for shape, p in zip(shapes, perms)]
        if [shapes[0][k] for k in kept[0]] != [shapes[1][k] for k in kept[1]]:
            break
        at = {k: perm[t] for k, t in zip(kept[far], kept[near])}
        order = sorted(at, key=at.get) + [k for k in range(len(shapes[far])) if k not in at]
        perm, tile = [order.index(k) for k in range(len(order))], there
        convert.erase()
    return tile, perm


def _is_before(op, other):
    """Whether `op` stands before `other`, in its block or in one around it."""
    host = get_op_in_block(other, op.block)
    return host is not None and op.is_before_in_block(host)


def _build_turned_round(a, func):
    """The slot seen as the tile of access `a`, whose first element is a multiple of `step` lanes known at run time, or
    which every lane holds (`step` 1): its lane round, turned by a convert_layout so that lanes `step` apart are rows of
    one lane, from its row on. For a store `step` is the tile's lanes, as all the lanes of a row are written."""
    from mlir.dialects import arith, memref
    from mlir.ir import InsertionPoint, MemRefType
    held, rest = min(a.layout.lanes, a.layout.columns), a.shape[1:]
    start, column = (a.first, 0) if a.in_every_lane else (a.start, a.column)
    step = 1 if a.in_every_lane else math.gcd(divisor(start), held)
    if not a.load and step % a.shape[0] == 0:
        step = a.shape[0]
    if a.shape[0] > step or not a.load and a.shape[0] != step or column or a.boxes:
        a.refuse(f"whose first element, a multiple of {step}, may be in any lane")
    of, run = MemRefType(a.tile.type), math.prod(rest)
    with InsertionPoint.at_block_begin(func.regions[0].blocks[0]):
        turned = memref.AllocOp(MemRefType.get([step, held // step, *rest], of.element_type, None, of.memory_space),
                                [], []).result
    with InsertionPoint(a.op):
        start = const_index(start) if isinstance(start, int) else start
        first = 0 if a.layout.rows == 1 and a.layout.columns == held else arith.MulIOp(
            arith.DivUIOp(start, const_index(held)).result, const_index(held)).result
        slot = a.build_cast(0 if first == 0 else a.offset_of(first), [held, *rest], a.strides)
        n = len(rest)
        ConvertLayoutOp(None, slot, turned, [n, *range(n)], [n + 1, n, *range(n)])
        row = arith.DivUIOp(arith.RemUIOp(start, const_index(held)).result, const_index(step)).result
        row = arith.MulIOp(row, const_index(run)).result if run != 1 else row
        strides = [math.prod(rest[k:]) for k in range(1, n + 1)]
        return _cast(turned, row, a.shape, [run * (held // step), *strides])


def _store_turned_round(a, func):
    """Store `a`, whose first element is a multiple of some lanes known at run time, made of the lane round it is in:
    the round turned as a load has it, the tile's rows written there, and the round turned back into the slot."""
    from mlir.ir import InsertionPoint
    a._view = _build_turned_round(a, func)
    turned = op_of(a._view.owner).operands[0]
    made = next(op_of(u.owner) for u in turned.uses if op_of(u.owner).name == ConvertLayoutOp.OPERATION_NAME)
    _copy(a)
    with InsertionPoint(a.op):
        ConvertLayoutOp(None, turned, made.operands[0], perm_of(made, "dst_perm"), perm_of(made, "src_perm"))


def _build_round_across(a, func):
    """The slot seen as the turned tile of load `a`, whose first element is a multiple, known at run time, of the
    `width` elements its axes across the lanes take: a row's lane round carried by one convert_layout to a buffer of as
    many such tiles as the round has, from the one the tile is."""
    from mlir.dialects import arith, memref
    from mlir.ir import InsertionPoint, MemRefType
    held, width = min(a.layout.lanes, a.layout.columns), math.prod(a.shape[k] for k in a.across)
    if divisor(a.start) % width or held % width or a.column or 0 in a.across:
        a.refuse(f"whose first element, a multiple of {divisor(a.start)}, may be in any lane")
    of, run = MemRefType(a.tile.type), math.prod(a.shape[1:])
    shape = [a.shape[0], held // width, *a.shape[1:]]
    across = [1, *(k + 1 for k in sorted(a.across, key=lambda k: -a.steps[k]))]
    rest = sorted((k for k in range(len(a.shape)) if k not in a.across), key=lambda k: -a.strides[k])
    with InsertionPoint.at_block_begin(func.regions[0].blocks[0]):
        turned = memref.AllocOp(MemRefType.get(shape, of.element_type, None, of.memory_space), [], []).result
    with InsertionPoint(a.op):
        first = arith.MulIOp(arith.DivUIOp(a.start, const_index(held)).result, const_index(held)).result
        slot = a.build_cast(a.offset_of(first), [held, *(a.shape[k] for k in rest)],
                            [a.layout.rows_per_lane, *(a.strides[k] for k in rest)])
        dims = [k and k + 1 for k in rest] + across
        ConvertLayoutOp(None, slot, turned, [len(rest), *range(len(rest))], [dims.index(k) for k in range(len(shape))])
        at = arith.DivUIOp(arith.RemUIOp(a.start, const_index(held)).result, const_index(width)).result
        at = arith.MulIOp(at, const_index(run)).result if run != 1 else at
        steps = [math.prod(a.shape[k + 1:]) for k in range(1, len(a.shape))]
        return _cast(turned, at, a.shape, [run * (held // width), *steps])


def _convert_across_lanes(a, func):
    """The tile of access `a`, which starts off lane 0 of the slot, carried by a convert_layout for each part of it
    that lies in one lane round of the slot and in one of the tile, one of whose two ends starts at lane 0; the rest
    of a tile read holds the pad. Rows bounded at run time are masked by a copy in each lane, on the slot's side."""
    from mlir.dialects import linalg
    from mlir.ir import InsertionPoint
    if a.boxes and not a.load:
        a.refuse("off lane 0 that fills a part of itself")
    box, masked, empty = a.region()
    rows = [m for m in masked if m[0]]
    for _, lo, hi in (m for m in masked if m[0] == 0):
        if const_int(lo) is None or const_int(hi) is None:
            a.refuse("off lane 0 whose lane axis has bounds of run time")
        box[0], empty = (const_int(lo), const_int(hi)), empty or const_int(lo) >= const_int(hi)
    low, high = box.pop(0, (0, a.shape[0]))
    row, column = divmod(a.column + low - a.boxes.get(0, (0, 0))[0], a.layout.columns)
    if row < 0 or column + high - low > a.layout.columns or a.layout.rows != 1 and a.start != 0 and \
            divisor(a.start) % a.layout.columns and column + high - low > a.layout.lanes:
        a.refuse("whose lane axis leaves a row of the tensor")
    with InsertionPoint(a.op):
        pad = _pad_of(a) if a.load and a.bounds else None
        moves_at_once = not empty and not box and not a.boxes and a.shape[0] <= a.layout.lanes and \
            low % a.layout.lanes and high - low <= a.layout.lanes - column % a.layout.lanes
        if pad is not None and not moves_at_once:
            _fill_with_the_pad(a, pad, a.boxes)
        while low < high and not empty:
            lane = column % a.layout.lanes
            width = min(a.layout.lanes - lane, high - low, *([a.layout.lanes - low % a.layout.lanes] if a.load else []))
            if lane and (low % a.layout.lanes not in (0, lane) if a.load else low):
                a.refuse(f"whose element {low} is in lane {lane}")
            start = a.element(row * a.layout.columns + column - lane)
            if a.load:
                _convert_lanes(a, func, start, lane, low, width, box, rows, pad if moves_at_once else None)
            else:
                _store_lanes(a, func, start, lane, low, width, box, rows)
            low, column = low + width, column + width


def _convert_lanes(a, func, start, lane, low, width, box, rows, pad):
    """`width` lanes of the slot from `lane` on, in the lane round that starts at element `start`, carried to the tile
    of `a` from its element `low` on, over the part `box` of the tile's other axes, of which `rows` [(axis, low,
    high)] are bounded at run time; copied where each stays in its lane."""
    (ahead, low), n, held = divmod(low, a.layout.lanes), a.shape, a.tile
    into = low != 0
    if n[0] > a.layout.lanes:
        run = math.prod(n[1:])
        n = [a.layout.lanes, *n[1:]]
        held = _cast(held, ahead * run, n, [run, *(math.prod(n[k + 1:]) for k in range(1, len(n)))])
    begin = {k: a.boxes.get(k, (0, 0))[0] for k in range(1, len(n))}
    whole = {k: tuple(x - begin[k] for x in box.get(k, (0, n[k]))) for k in begin}
    parts = _in_bounds_parts(a, a.offset_of(start), whole)
    if pad is not None and sum(_count(part) for part, _ in parts) < _count(whole):
        _fill_with_the_pad(a, pad, a.boxes)
    for part, row in parts:
        part = {k: (lo + begin[k], hi + begin[k]) for k, (lo, hi) in part.items()}
        sizes = [hi - lo for lo, hi in part.values()]
        shape = [width if into and low != lane else min(a.layout.lanes, a.layout.columns), *sizes]
        if into and low == lane:
            shape[0] = min(shape[0], n[0])
        slot, tile = a.build_cast(row, shape, a.strides), held
        if into and low == lane:
            tile = _part(tile, {0: (0, shape[0]), **part}, n)
            lanes = (0, const_index(lane), const_index(lane + width))
            _build_masked_copy(slot, tile, [lanes, *rows], pad, {k: lo for k, (lo, _) in part.items()})
            continue
        if rows:
            slot, view = _build_buffer_like(slot, a, func), slot
            _build_masked_copy(view, slot, rows, _pad_of(a), {k: lo for k, (lo, _) in part.items()})
        if not into:
            tile = _part(tile, {0: (0, width), **part}, n)
        axes = list(range(len(shape)))
        ConvertLayoutOp(None, slot, tile, axes, axes,
                        static_offsets=[low, *(lo for lo, _ in part.values())] if into else [lane] + [0] * len(sizes),
                        static_sizes=[width, *sizes], static_strides=[1] * len(shape), into_window=into, pad=pad)


def _store_lanes(a, func, start, lane, low, width, box, rows):
    """`width` lanes from lane `low` on of the tile of store `a` carried to the slot, from `lane` on in the lane round
    that starts at element `start`, over the part `box` of the tile's other axes, of which `rows` are bounded at run
    time."""
    n = [min(a.layout.lanes, a.layout.columns), *a.shape[1:]]
    tile, slot = a.tile, a.build_cast(a.offset_of(start), n, a.strides)
    part = {0: (0, width), **{k: box.get(k, (0, size)) for k, size in enumerate(a.shape) if k}}
    into, axes, view = lane != 0, list(range(len(n))), slot
    if rows:
        slot = made = _build_buffer_like(view, a, func)
    if into:
        tile = _part(tile, part, a.shape)
    else:
        slot = _part(slot, part, n)
    ConvertLayoutOp(None, tile, slot, axes, axes, static_offsets=[
        lane or low, *(lo for lo, _ in list(part.values())[1:])], static_sizes=[hi - lo for lo, hi in part.values()],
                    static_strides=[1] * len(axes), into_window=into)
    if rows:
        held = {k: ends for k, ends in part.items() if k}
        lanes = [(0, const_index(lane), const_index(lane + width))] if width < n[0] else []
        _build_masked_copy(_part(made, held, n), _part(view, held, n), lanes + rows, None,
                           {k: lo for k, (lo, _) in held.items()})


def _build_buffer_like(view, a, func):
    """A buffer of the shape of `view`, for the block of access `a`."""
    from mlir.ir import MemRefType
    ty = MemRefType(view.type)
    buffer = build_a_scratchpad_alloc(func, list(ty.shape), ty.element_type)
    allocate_in(buffer, a.op.block)
    return buffer


def _parts_within_a_mask(a, row, box, strides, masked):
    """_in_bounds_parts of store `a`, whose bounds `masked` leave what is past the slot as it is; None where
    the rows it starts at are not known, or it would be cut along an axis they do not bound, or lose a part."""
    if not isinstance(row, int) and values_of(row, a.known) is None:
        return None
    parts = _in_bounds_parts(a, row, box, strides)
    bounded = {k for k, _, _ in masked}
    if any(part[k] != box[k] for part, _ in parts for k in box if k not in bounded) or \
            sum(_count(part) for part, _ in parts) != _count(box):
        return None
    return parts


def _in_bounds_parts(a, row, box, strides=None):
    """[(part, lane row)]: the part `box` of access `a`'s axes, the lane axis in lane rounds, `strides` lane rows a
    step or the tile's, from lane row `row` on, each part in the slot's bounds and with the row it starts at. What
    nothing moves."""
    from mlir.dialects import arith
    strides = strides or a.strides
    rows, size = values_of(row, a.known) if not isinstance(row, int) else [row], a.layout.rows_per_lane
    start = sum(lo * strides[k] for k, (lo, _) in box.items())
    last = sum((hi - 1) * strides[k] for k, (_, hi) in box.items())
    begun = [r for r in rows or () if r + start < size and r + last >= 0]
    if all(0 <= r + start and r + last < size for r in begun):
        at = _add(row, start)
        if rows and not begun:
            return [(box, 0)]
        held = []
        if any(r + start >= size for r in rows or ()):
            held.append((arith.CmpIPredicate.sle, size - start - 1))
        if any(r + last < 0 for r in rows or ()):
            held.append((arith.CmpIPredicate.sge, -start))
        for where, bound in held:
            at = arith.SelectOp(arith.CmpIOp(where, row, const_index(bound)).result, at, const_index(0)).result
        return [(box, at)]
    steps = [strides[k] for k, (lo, hi) in box.items() if k or hi - lo > 1]
    held = {k: (lo, min([hi, *(step // strides[k] for step in steps if step > strides[k] > 0)]))
            for k, (lo, hi) in box.items()}
    if held != box:
        return _in_bounds_parts(a, row, held, strides)
    axis = max((k for k, (lo, hi) in box.items() if hi - lo > 1), key=lambda k: strides[k])
    (lo, hi), step = box[axis], strides[axis]
    cuts = {lo, hi}
    for r in (r for r in begun if r + start < 0):
        cuts |= {hi - 1 - (r + last) // step, lo - (r + start) // step}
    for r in (r for r in begun if r + last >= size):
        out = max(lo, hi + (size - 1 - r - last) // step)
        cuts |= {out, out + 1} if r + start + (out - lo) * step < size else {out}
    cuts = sorted(c for c in cuts if lo <= c <= hi)
    return [part for ends in zip(cuts, cuts[1:]) for part in _in_bounds_parts(a, row, {**box, axis: ends}, strides)]


def _count(box):
    """How many elements the rectangle `box` {axis: (low, high)} has."""
    return math.prod(hi - lo for lo, hi in box.values())


def _may_write(op, use):
    """Whether `op` states that it writes the buffer it takes at `use`, or states nothing it does to it."""
    effects = effects_on(op, op.operands[use.operand_number])
    return "write" in effects or not effects


def _end(op, at):
    """The place of the last op `op`, a loop or a branch, holds; any other op's own."""
    return max(at[o] for o in walk(op) if o in at) if op.name.startswith("scf.") else at[op]


def _is_alloc(v):
    return name_of(producer(v)) == "memref.alloc"


def _is_never_negative(v, held=()):
    """Whether an integer is 0 or more by the operations that make it, one a loop carries where its init and its yield
    are when it is (`held`: those taken to be)."""
    from mlir.ir import BlockArgument
    if v in held:
        return True
    is_, o = lambda x: _is_never_negative(x, held), producer(v)
    if isinstance(v, BlockArgument):
        loop = op_of(v.owner.owner)
        if name_of(loop) != "scf.for":
            return False
        if v.arg_number == 0:
            return is_(loop.operands[0])
        held, k = (*held, v), v.arg_number
        return is_(loop.operands[2 + k]) and is_(list(v.owner)[-1].operands[k - 1])
    name = name_of(o)
    if name == "arith.constant":
        return (const_int(v) or 0) >= 0
    if name == "arith.maxsi":
        return any(is_(x) for x in o.operands)
    if name == "arith.select":
        return all(is_(x) for x in list(o.operands)[1:])
    return name == "pytorchsim.program_id" or name in _NEVER_NEGATIVE and all(is_(x) for x in o.operands)


def _direct_writer(a, accesses, at):
    """The one op that makes the tile store `a` takes, when it may write the slot itself: it writes all of the tile and
    only `a` reads it, in one block, and the slot is not accessed from there to `a`; for a store of a part of the tile,
    a fused dot, whose body can keep the rest of the slot, all of the tile in the slot's bounds; else None."""
    if not _is_alloc(a.tile) or a.region()[2] or a.boxes:
        return None
    a.keeps_a_part = bool(a.bounds) and not a.fills_its_padding()
    users = [u for u in a.tile.uses if op_of(u.owner) != a.op]
    if len(users) != 1:
        return None
    writer, slot = op_of(users[0].owner), users[0].operand_number
    if not _writes_unread(writer, slot, a) or writer.block != a.op.block or \
            a.keeps_a_part and (writer.name != FUSED_DOT_OP or not a.in_bounds({})):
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
    if a.boxes or masked or empty or a.leaves_lanes or any(lo for lo, _ in box.values()):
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
    if cut and (len(cut) > 1 or cut[0] == 0 or shape[0] > a.layout.lanes or any(n != 1 for n in shape[1:cut[0]])):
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
    """Whether `op` writes all of the tile it takes at operand `k` and reads none of it."""
    if a.leaves_lanes and not op.name.startswith("linalg."):
        return False
    if op.name == TransferOp.OPERATION_NAME:
        return is_load(op) and not is_scratchpad_access(op) and k == 2 and op.opview.subview is None
    if op.name == FUSED_DOT_OP:
        return 3 <= k < 3 + operand_segments(op)[3] and _is_indexed_as_the_product(op, k) and _is_run_of_words(a)
    if op.name == ConvertLayoutOp.OPERATION_NAME:
        return k == 1 and a.view.type == a.tile.type and not any(
            n in op.attributes for n in ("into_window", "static_offsets"))
    if not op.name.startswith("linalg.") or "operandSegmentSizes" not in op.attributes:
        return False
    args = op.regions[0].blocks[0].arguments
    return k >= operand_segments(op)[0] and len(args) == len(op.operands) and not list(args[k].uses)


def _get_store_back(a, accesses, at):
    """The store that puts the tile of load `a` back where it came from, when what changes the tile in between may
    change the slot itself: the slot is that tile, whole and in its bounds, nothing else accesses it between the two and
    nothing reads the tile after them; else None."""
    if a.turned or a.starts_off_lane_0 or a.starts_in_any_lane or not _is_alloc(a.tile) or any(a.region()) or \
            not a.in_bounds({}):
        return None
    back = [s for s in accesses if s.op.operands[2] == a.tile and s is not a]
    if len(back) != 1 or back[0].load or back[0].slot != a.slot or back[0].tile != a.tile:
        return None
    s = back[0]
    first = [x.op.operands[1] for x in (a, s)]
    if s.turned or any(s.region()) or a.strides != s.strides or a.view.type != a.tile.type or s.op.block != a.op.block or \
            first[0] != first[1] and (const_int(first[0]) is None or const_int(first[0]) != const_int(first[1])):
        return None
    between = range(at[a.op] + 1, at[s.op])
    hosts = [get_op_in_block(op_of(u.owner), a.op.block) for u in a.tile.uses if op_of(u.owner) not in (a.op, s.op)]
    if any(h is None or at[h] not in between for h in hosts) or any(
            o.slot == a.slot and at[o.op] in between for o in accesses):
        return None
    return s


def _reads_a_view(a, stores, at):
    """Whether every op that reads the tile of load `a`, or a view of it, may read the slot instead: the load is the
    tile's one writer and whole, and in the slot's bounds, its readers follow it in its block, and none comes after a
    write of the slot but one that writes in place."""
    box, masked, empty = a.region()
    if not _is_alloc(a.tile) or box or empty or not a.in_bounds({}):
        return False
    same = a.view.type == a.tile.type
    if masked and not all(op_of(u.owner) == a.op or _may_mask(op_of(u.owner), u.operand_number) for u in a.tile.uses):
        return False
    if not same and _reshapes_of(a, a.tile, a.view.type) is None:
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
                    reader.name.startswith("linalg.") or reader.name == TransferOp.OPERATION_NAME
                    or _is_operand_of_a_dot(a, u, reader) or _runs_of_a_dots_rows(a, o)
                    or gathers_windows(reader) and o == reader and u.operand_number == 0):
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


def _may_mask(op, k):
    """Whether `op` is elementwise and has an index of its own for each axis of its operand `k`."""
    maps, iters = indexing_maps(op), iterator_types(op)
    return op.name == "linalg.generic" and all(t == parallel_iterator() for t in iters) and \
        maps[k].is_projected_permutation


def _mask_the_readers(a):
    """The bounds of the tile of load `a`, a part of it, as a mask in the body of each op that reads it: the pad past
    them, but for a use that takes none of it (_takes_no_pad)."""
    from mlir.dialects import arith
    from mlir.ir import AffineDimExpr, InsertionPoint
    with InsertionPoint(a.op):
        pad = _pad_of(a)
    for u in [u for u in a.tile.uses if op_of(u.owner) != a.op]:
        op, k = op_of(u.owner), u.operand_number
        block, dims = op.regions[0].blocks[0], [AffineDimExpr(e).position for e in indexing_maps(op)[k].results]
        read, uses = block.arguments[k], _get_uses_of_the_pad(a, op, k)
        if not uses:
            continue
        with InsertionPoint.at_block_begin(block), op.location:
            keep = _build_mask([(dims[axis], low, high) for axis, low, high in a.region()[1]], {})
            kept = arith.SelectOp(keep, read, pad).result
        for user, n in uses:
            user.operands[n] = kept


def _get_uses_of_the_pad(a, op, k):
    """The uses (op, operand) in the body of `op`, which reads the tile of load `a` at operand `k`, that may take the
    pad past the bounds of the tile."""
    from mlir.ir import AffineDimExpr
    args = op.regions[0].blocks[0].arguments
    if op.name == FUSED_DOT_OP:
        read, at = args[k - 2 - operand_segments(op)[3]], [args[len(args) - 2], args[len(args) - 1]]
    else:
        read, at = args[k], [AffineDimExpr(e).position for e in indexing_maps(op)[k].results]
    bounds = [(at[axis], low, high, a.shape[axis]) for axis, low, high in a.region()[1]]
    uses = [(op_of(u.owner), u.operand_number) for u in read.uses]
    return [(user, n) for user, n in uses if not _takes_no_pad(user, n, bounds, a.known)]


def _is_pad_unread(a):
    """Whether no op that reads the tile of load `a`, bounded at run time, takes its pad."""
    uses = [(op_of(u.owner), u.operand_number) for u in a.tile.uses if op_of(u.owner) != a.op]
    return bool(a.region()[1]) and all(
        (op.name == "linalg.generic" and _may_mask(op, k)
         or k >= 3 + (operand_segments(op)[3] if op.name == FUSED_DOT_OP else 0) and _is_indexed_as_the_product(op, k))
        and not _get_uses_of_the_pad(a, op, k) for op, k in uses)


def _takes_no_pad(user, n, bounds, known):
    """Whether `user`, an op of a body, takes its operand `n`, itself or a cast of it, for no index outside of `bounds`,
    [(index, low, high, size)]: every use is an arm of a select whose compare leaves the arm out there."""
    if user.name in ("arith.extf", "arith.truncf", "arith.bitcast"):
        return all(_takes_no_pad(op_of(u.owner), u.operand_number, bounds, known) for u in user.results[0].uses)
    return user.name == "arith.select" and n > 0 and all(
        _is_left_out(user.operands[0], n == 1, *bound, known) for bound in bounds)


def _is_left_out(cond, holds, index, low, high, size, known):
    """Whether `cond` is `holds` for no `index`, a dim of a linalg.generic or a value, of `size`, outside of [low,
    high): a compare of the index and what is the same for the whole tile, by its cases_of over programs and trips."""
    from mlir.ir import IntegerAttr
    o = producer(cond)
    if o is None or o.name != "arith.cmpi" or IntegerAttr(o.attributes["predicate"]).value != _SLT:
        return False
    (left, first), (right, last) = (linear(v, {}, casts=True) for v in o.operands)
    dim_of = lambda v: IntegerAttr(p.attributes["dim"]).value if (p := producer(v)) and p.name == "linalg.index" else v
    along = [v for v in left if dim_of(v) == index]
    if len(along) != 1 or left[along[0]] != 1:
        return False
    rest = [(v, -k) for v, k in left.items() if v != along[0]] + list(right.items())
    cases = cases_of([low, high, *(v for v, _ in rest)], known)

    def is_inside(lo, hi, *at):
        end = min(max(last - first + sum(k * x for (_, k), x in zip(rest, at)), 0), size)
        taken = (0, end) if holds else (end, size)
        return taken[0] >= taken[1] or lo <= taken[0] and taken[1] <= hi
    return cases is not None and all(is_inside(*case) for case in cases)


def _is_operand_of_a_dot(a, use, op):
    """Whether `op` is a dot that takes the tile of load `a` itself at `use`, as x, as w or in its body, and may take it
    from the slot."""
    k = use.operand_number
    return op.name in DOT_OPS and op_of(use.owner) == op and (k < 2 or _is_indexed_as_the_product(op, k)) and \
        _is_run_of_words(a)


def _is_indexed_as_the_product(op, k):
    """Whether operand `k` of `op` is one of a fused dot's body that has an element for each of the product."""
    from mlir.ir import AffineMap, AffineMapAttr, ArrayAttr
    if op.name != FUSED_DOT_OP or not 3 <= k < 3 + sum(operand_segments(op)[3:5]):
        return False
    return AffineMapAttr(ArrayAttr(op.attributes["consumer_maps"])[k - 3]).value == AffineMap.get_identity(2)


def _is_run_of_words(a):
    """Whether each lane round of the tile of `a` is one run of the lane's words in the slot, from a whole word on."""
    from mlir.ir import MemRefType
    if len(a.shape) != 2:
        return False
    first, word = values_of(a.op.operands[1], a.known), WORD_BITS // MemRefType(a.tile.type).element_type.width
    if first is None and _known_divisor(a.first, a.known) % (a.layout.columns * word):
        return False
    return a.strides[1] == 1 and not any(
        n % word for n in (a.strides[0], a.shape[1], *(a.layout.position(a.layout.element(e))[1] for e in first or ())))


def _known_divisor(v, known):
    """divisor of `v`, a term of a sum that the loops and the launch give known values by those."""
    values, o = values_of(v, known), producer(v)
    if values is not None:
        return math.gcd(*values)
    if name_of(o) == "arith.addi":
        return math.gcd(*(_known_divisor(x, known) for x in o.operands))
    return divisor(v)


def _runs_of_a_dots_rows(a, collapse):
    """(count, rows, pitch) of the runs that the rows of a dot's x lie in when `collapse` makes them of the tile of load
    `a`, only dots read them, and the slot has them in more than one run, each of whole registers of rows; else None."""
    from ..target_specific import target
    if collapse.name != "memref.collapse_shape" or len(reassoc_groups(collapse)) != 2 or a.shape[0] == 1:
        return None
    lanes, rows = reassoc_groups(collapse)
    readers = [(op_of(u.owner), u.operand_number) for u in collapse.results[0].uses]
    if lanes != [0] or not readers or any(o.name not in DOT_OPS or k for o, k in readers):
        return None
    axes = [k for k in rows if a.shape[k] != 1]
    run, inner = 1, len(axes)
    while inner and a.strides[axes[inner - 1]] == run:
        inner -= 1
        run *= a.shape[axes[inner]]
    outer = axes[:inner]
    if not outer or run % (target().dot_rows(a.tile.type.element_type) or a.layout.lanes) or any(
            a.strides[p] != a.strides[q] * a.shape[q] for p, q in zip(outer, outer[1:])):
        return None
    first, pitch = values_of(a.op.operands[1], a.known), a.strides[outer[-1]]
    word = WORD_BITS // a.tile.type.element_type.width
    if first is None or any(n % word for n in (
            pitch, a.strides[0], *(a.layout.position(a.layout.element(e))[1] for e in first))):
        return None
    return math.prod(a.shape[k] for k in outer), run, pitch


def _read_runs(a, collapse):
    """The dots that read `collapse` of the tile of load `a` read the slot, an axis for the runs of rows and one for the
    rows of a run."""
    from mlir.ir import AffineExpr, AffineMap, InsertionPoint
    count, run, pitch = _runs_of_a_dots_rows(a, collapse)
    with InsertionPoint(a.op):
        view = a.build_cast(a.offset, [a.shape[0], count, run], [a.strides[0], pitch, 1])
    for u in list(collapse.results[0].uses):
        dot = op_of(u.owner)
        maps = indexing_maps(dot)
        k, m = maps[0].results
        maps[0] = AffineMap.get(maps[0].n_dims, 0, [k, AffineExpr.get_floor_div(m, run), AffineExpr.get_mod(m, run)])
        dot.operands[0] = view
        set_indexing_maps(dot, maps)
    collapse.erase()


def _reshapes_of(a, v, ty):
    """[(reshape, the type of its result)] of every view of `v`, the tile of load `a` or a view of it, when `v` is of
    type `ty`; None when one is no reshape or has no strided type there, but for one _runs_of_a_dots_rows takes."""
    out = []
    for o in [op_of(u.owner) for u in v.uses]:
        if is_view(o) and not (v == a.tile and _runs_of_a_dots_rows(a, o)):
            to = _reshaped_type(o, ty)
            rest = _reshapes_of(a, o.results[0], to) if to is not None else None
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
    """Whether linalg op or fused dot `op` reads its operand `k`, load `load`'s tile and no view of it, element for
    element as it writes `store`'s."""
    if op.name == FUSED_DOT_OP:
        return op.operands[k] == load.tile and _is_indexed_as_the_product(op, k) and _is_same_place(load, store)
    maps, iters = indexing_maps(op), iterator_types(op)
    if maps is None or iters is None or any(t != parallel_iterator() for t in iters):
        return False
    out = next(i for i, v in enumerate(op.operands) if v == store.tile)
    return op.operands[k] == load.tile and maps[k] == maps[out] and _is_same_place(load, store)


def _is_same_place(load, store):
    """Whether the two accesses of one slot start at the same element and step alike."""
    return load.strides == store.strides and (
        load.op.operands[1] == store.op.operands[1]
        or None is not const_int(load.op.operands[1]) == const_int(store.op.operands[1]))


def _drop_buffer(buffer, instead):
    """Every use of the alloc `buffer` made one of `instead`; the transfer about to be erased keeps it."""
    for u in list(buffer.uses):
        o = op_of(u.owner)
        if o.name != TransferOp.OPERATION_NAME or not is_scratchpad_access(o) or u.operand_number != 2:
            o.operands[u.operand_number] = instead


def _write_the_slot(a, stores):
    """The writer of store `a`'s tile writes the slot: its view stands where the writer does, and the bounds of a part
    of the tile become a mask in its body, which it may have to write other `stores` of."""
    view, writer = a.view, a.writer
    made = producer(view)
    if made != producer(a.op.operands[0]):
        _move_before(made, writer)
    if a.keeps_a_part:
        for bound in (b for ends in a.bounds.values() for b in ends):
            _move_before(producer(bound), writer)
        k = next(k for k, v in enumerate(writer.operands) if v == a.tile)
        shared = [s for s in stores if s.writer == writer]
        fused = fuse_mask_into_dot(writer, k, view, a.bounds)
        for s in shared:
            s.writer = fused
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
    """The region access `a` moves copied between its tile and the slot by one linalg.generic, or by one for each part
    of it in the slot's bounds; the rest of a tile read holds the pad."""
    from mlir.dialects import linalg
    from mlir.ir import InsertionPoint
    box, masked, empty = a.region()
    unread = a.load and not a.boxes and not box and _is_pad_unread(a)
    masked = [] if unread else masked
    with InsertionPoint(a.op):
        pad = _pad_of(a) if a.load and a.bounds and not unread else None
        if pad is not None:
            for part in [a.boxes] if empty else _around(box, a.boxes, a.shape):
                _fill_with_the_pad(a, pad, part)
        if empty:
            return
        if a.shape[0] > a.layout.lanes and not a.boxes and any(k == 0 for k, _, _ in masked):
            return _copy_rounds(a, box, masked, pad)
        inner = {k: v for k, v in box.items() if k not in a.boxes}
        if a.load and not a.turned and not a.starts_in_any_lane and not a.in_bounds(inner):
            parts = _in_bounds_parts(a, a.offset, a.extent(inner))
            if pad is not None and sum(_count(part) for part, _ in parts) < _count(a.extent(inner)):
                _fill_with_the_pad(a, pad, a.boxes)
            for part, row in parts:
                _copy_part(a, part, row, masked, pad)
            return
        cut = not a.load and masked and not a.turned and not a.starts_in_any_lane and not a.in_bounds(inner)
        if cut and (parts := _parts_within_a_mask(a, a.offset, a.extent(inner), a.strides, masked)):
            for part, row in parts:
                _copy_part(a, part, row, masked, pad)
            return
        tile, view = _part(a.tile, box, a.shape), _part(a.view, inner, list(a.view.type.shape))
        _build_masked_copy(*((view, tile) if a.load else (tile, view)), masked, pad, {})


def _copy_part(a, part, row, masked, pad):
    """_copy of the part `part` of access `a` (_in_bounds_parts), which starts at lane row `row`."""
    from mlir.ir import MemRefType
    lanes, held = a.layout.lanes, MemRefType(a.tile.type).get_strides_and_offset()[0]
    low, high = a.boxes.get(0, (0, a.shape[0]))
    first = part[0][0] * lanes
    sizes = [min(high - low, part[0][1] * lanes) - first, *(hi - lo for k, (lo, hi) in part.items() if k)]
    at = {k: a.boxes.get(k, (0, 0))[0] + lo for k, (lo, _) in part.items() if k}
    if first:
        tile = _cast(a.tile, part[0][0] * held[0] + sum(lo * held[k] for k, lo in at.items()), sizes, held)
    else:
        tile = _part(a.tile, {0: (low, low + sizes[0]), **{k: (lo, lo + sizes[k]) for k, lo in at.items()}}, a.shape)
    firsts = {0: first, **{k: lo for k, (lo, _) in part.items() if k}}
    view = a.build_cast(row, sizes, a.strides)
    _build_masked_copy(*((view, tile) if a.load else (tile, view)), masked, pad, firsts)


def _fill_with_the_pad(a, pad, box):
    """The part `box` of the tile of access `a` written with `pad`: a part of the lanes, which no buffer starts at, by
    a select that keeps the lanes before it."""
    from mlir.dialects import linalg
    low, high = box.get(0, (0, a.shape[0]))
    if low == 0:
        linalg.fill(pad, outs=[_part(a.tile, box, a.shape)])
    elif high == a.shape[0]:
        part = _part(a.tile, {k: v for k, v in box.items() if k}, a.shape)
        _build_masked_copy(part, part, [(0, const_index(0), const_index(low))], pad, {})
    else:
        a.refuse(f"that fills lanes {low} to {high} of itself with its pad")


def _around(box, within, shape):
    """The rectangles that together are what the rectangle `within` holds outside `box`."""
    out, left = [], dict(within)
    for axis, (low, high) in box.items():
        first, end = left.get(axis, (0, shape[axis]))
        out += [{**left, axis: side} for side in ((first, low), (high, end)) if side[0] < side[1]]
        left[axis] = low, high
    return out


def _copy_rounds(a, box, masked, pad):
    """_copy of a tile bounded along its lane axis, whose slot may end at the bound: a run of lane rounds up to each
    round the bound can end in, taken at the slot's start, where the bound masks all of it, when the tile ends before
    it; none where no value of the bound leaves anything."""
    from mlir.dialects import arith, linalg
    from mlir.ir import MemRefType
    lanes, high = a.layout.lanes, next(hi for k, _, hi in masked if k == 0)
    ends = values_of(high, a.known)
    if ends is None:
        a.refuse("whose lane axis has a bound of no known values")
    ends = sorted({min(-(-e // lanes) * lanes, a.shape[0]) for e in ends if e > 0})
    held, _ = MemRefType(a.tile.type).get_strides_and_offset()
    rest = [box.get(k, (0, n)) for k, n in enumerate(a.shape) if k]
    inner = lambda strides: sum(lo * step for (lo, _), step in zip(rest, strides[1:]))
    view = lambda v, row, size, strides: _cast(v, row, [size, *(hi - lo for lo, hi in rest)], strides)
    part = lambda first, size: view(a.tile, first // lanes * held[0] + inner(held), size, held)
    for first, end in zip([0] + ends, ends):
        row = _add(a.offset, first // lanes * a.strides[0] + inner(a.strides))
        if first:
            reached = arith.CmpIOp(arith.CmpIPredicate.sgt, high, const_index(first)).result
            row = arith.SelectOp(reached, const_index(row) if isinstance(row, int) else row, const_index(0)).result
        ends_at = (view(a.op.operands[0], row, end - first, a.strides), part(first, end - first))
        _build_masked_copy(*(ends_at if a.load else ends_at[::-1]), masked, pad, {0: first} if first else {})
    end = max(ends, default=0)
    if pad is not None and end < a.shape[0]:
        linalg.fill(pad, outs=[part(end, a.shape[0] - end)])


def _add(row, constant):
    """`row`, an int or an index value, and `constant`."""
    from mlir.dialects import arith
    return row + constant if isinstance(row, int) else arith.AddIOp(row, const_index(constant)).result if constant else row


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


def _build_mask(masked, firsts):
    """Whether each index of `masked` [(dim of the linalg op around, low, high)], counted from `firsts` {dim: int}, is
    in [low, high); None where that is always."""
    from mlir.dialects import arith
    from mlir.ir import IndexType, IntegerAttr, IntegerType, Operation
    keep = None
    for axis, low, high in masked:
        k = Operation.create("linalg.index", results=[IndexType.get()],
                             attributes={"dim": IntegerAttr.get(IntegerType.get_signless(64), axis)}).results[0]
        k = _add(k, firsts.get(axis, 0))
        for pred, bound in ((arith.CmpIPredicate.sge, low), (arith.CmpIPredicate.slt, high)):
            if pred == arith.CmpIPredicate.sge and const_int(bound) == 0:
                continue
            inside = arith.CmpIOp(pred, k, bound).result
            keep = inside if keep is None else arith.AndIOp(keep, inside).result
    return keep


def _build_masked_copy(src, dst, masked, pad, firsts, repeated=()):
    """A linalg.generic that writes `src` into `dst` where every index of `masked` [(axis, low, high)], counted from
    `firsts` {axis: int}, is in [low, high), and elsewhere `pad`, or what `dst` held when that is None. `src` has one
    row of each axis of `repeated`."""
    from mlir.dialects import arith, linalg
    from mlir.ir import (
        AffineExpr, AffineMap, AffineMapAttr, ArrayAttr, DenseI32ArrayAttr, InsertionPoint, MemRefType, Operation)
    t = MemRefType(src.type)
    rank = len(t.shape)
    ident = AffineMapAttr.get(AffineMap.get_identity(rank))
    read = AffineMapAttr.get(AffineMap.get(rank, 0, [
        AffineExpr.get_constant(0) if k in repeated else AffineExpr.get_dim(k) for k in range(rank)]))
    gen = Operation.create(
        "linalg.generic", results=[], operands=[src, dst],
        attributes={"indexing_maps": ArrayAttr.get([read, ident]),
                    "iterator_types": ArrayAttr.get([parallel_iterator()] * len(t.shape)),
                    "operandSegmentSizes": DenseI32ArrayAttr.get([1, 1])}, regions=1)
    block = gen.regions[0].blocks.append(t.element_type, t.element_type)
    with InsertionPoint(block):
        keep = _build_mask(masked, firsts)
        x, held = block.arguments
        linalg.YieldOp([x if keep is None else arith.SelectOp(keep, x, held if pad is None else pad).result])
