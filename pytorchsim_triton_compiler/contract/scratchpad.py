"""A lane's scratchpad bytes: where each element of a tensor the scratchpad holds between kernels lies, the size the
compiler allocates for an axis, the bytes of a tile banked across its smallest axis, and the share of a lane a graph
may keep tensors in."""
import math
from typing import NamedTuple

SUBLANES = 8
"""The rows of a tensor in the scratchpad are padded to a multiple of, as XLA pads a tensor's second-last dimension."""


class ScratchpadLayout(NamedTuple):
    """A dense tensor in the scratchpad, by its shape alone: one dimension, `columns` long and `step` elements a step in
    memory, over the `lanes`, one lane round after another; a lane holds each round's `rows` (every other dimension) in
    turn, in memory order but for one dimension, `inner_rows` long and `inner_step` rows a step, whose rows lie
    together: 0 rows for every one in memory order."""
    rows: int
    columns: int
    lanes: int
    step: int = 1
    inner_rows: int = 0
    inner_step: int = 1

    @property
    def in_memory_order(self):
        """Whether the slot orders the elements as memory does."""
        return self.step == 1 and self.inner_step == 1

    @property
    def run_rows(self):
        """The rows that lie together in memory order's steps of `inner_step`."""
        return self.inner_rows or self.rows

    @property
    def lane_rounds(self):
        return -(-self.columns // self.lanes)

    @property
    def padded_rows(self):
        """The rows a lane round takes, padding included; a tensor of one row has none, its lane rounds are
        contiguous."""
        return self.rows if self.rows == 1 else _whole_sublanes(self.rows)

    def element(self, k):
        """The tensor's element `k`, numbered in memory order, in the order of the slot: a row of `columns` after
        another."""
        outer, k = divmod(k, self.columns * self.step)
        column, inner = divmod(k, self.step)
        return self.row(outer * self.step + inner) * self.columns + column

    def row(self, r):
        """The place among a lane round's rows of the `r`-th in memory order."""
        outer, r = divmod(r, self.run_rows * self.inner_step)
        row, inner = divmod(r, self.inner_step)
        return (outer * self.inner_step + inner) * self.run_rows + row

    def is_in_a_dimension(self, step, n, first=0):
        """Whether `n` elements from `first`, `step` apart in memory, are as evenly apart in the order of the slot: a
        run past the end of a dimension is not."""
        return self.in_memory_order or step >= 0 and \
            self.element(first + step * (n - 1)) - self.element(first) == self.element(step) * (n - 1)

    def at_dimensions(self, n, step):
        """`n` elements, `step` apart in memory, as [(size, step)] innermost first, cut where they leave a dimension of
        the slot, if they go through whole ones of a power of two steps: a tensor walked flat, its rows that lie
        together, the others, then its lanes."""
        together = (self.inner_step, self.inner_step * self.run_rows) if self.inner_step != 1 else ()
        apart = {r // self.step * self.columns * self.step + r % self.step for r in together}
        for run in sorted({*apart, self.step, self.step * self.columns}) if not self.in_memory_order else ():
            if 0 < step < run < n * step and n * step % run == 0 and math.log2(run / step).is_integer():
                return [(run // step, step), *self.at_dimensions(n * step // run, run)]
        return [(n, step)]

    def has_row_of(self, k):
        """Whether the row of element `k`, in memory order, is one the slot has, padding included; a tensor of one row
        has its lane rounds alone."""
        return self.rows == 1 or self.element(k) // self.columns < self.padded_rows

    def runs_over_rows(self, step, n):
        """Whether `n` steps of whole lane rounds go on from one row of the slot into the next, and end with a row."""
        return self.step == 1 and 0 < step < self.columns and step % self.lanes == 0 == self.columns % step and \
            step * n > self.columns and step * n % self.columns == 0

    def run_of(self, axes, first, known=0):
        """The run of elements that the tile of a load is a part of, where the axes that walk the lanes do not step one
        after another from an element to the next, up to whole lane rounds: some elements between are not the tile's, or
        an axis ends inside a round. `axes` [(elements a step, size)] of two or more elements, the least step first;
        the tile starts at element `first` past a multiple of `known`, 0 for none. (The run's first element past that
        multiple; its length, whole rows or whole lane rounds of one; [(size, the tile's first place)] of each axis, the
        least step first, after that of the elements between where the least step is not 1.) None for any other tile,
        and for one whose run the slot does not have as such."""
        held, width, turned = min(self.lanes, self.columns), 1, True
        for step, n in axes:
            if step < 1:
                return None
            if step % held:
                turned = turned and step == width and not (step < held < step * n and step * n % held)
                width *= n
        if not axes or not self.in_memory_order or turned and (width <= held or width % held == 0):
            return None
        return self._digits_of(axes, first, known)

    def _digits_of(self, axes, first, known):
        """run_of for any tile whose axes are each a multiple of the one before."""
        if first < 0:
            return None
        walked = [*([(1, 1)] if axes[0][0] != 1 else []), *axes]
        if any(above % step for (step, _), (above, _) in zip(walked, walked[1:])):
            return None
        sizes = [*(above // step for (step, _), (above, _) in zip(walked, walked[1:])), walked[-1][1]]
        run = walked[-1][0] * sizes[-1]
        digits = [(size, first % run // step % size) for (step, _), size in zip(walked, sizes)]
        if any(size < at + n for (_, n), (size, at) in zip(walked, digits)) or known % run or \
                run % self.columns and (run % self.lanes or self.columns % run) or \
                first // run * run + run > self.padded_rows * self.columns:
            return None
        return first // run * run, run, digits

    def whole_run_of(self, axes, first, known=0):
        """run_of for a tile that runs past a row whose elements the slot does not follow with the next row's: it has
        another dimension than the last over the lanes, or rows shorter than them, as 4096 of 6 read in one flat loop.
        The run is the whole tensor in memory order, one digit for a tile of one axis that steps an element and starts
        a lane round. None for a tile of one axis that the compiler moves row by row, of no more rows than lanes."""
        size, axes = self.rows * self.columns, [(step, n) for step, n in axes if n != 1]
        if not axes or axes[0][0] < 1 or first < 0 or self.rows == 1 or size % self.lanes or self.inner_step != 1:
            return None
        flat = len(axes) == 1 and axes[0][0] == 1
        if self.in_memory_order:
            if self.columns >= self.lanes or axes[0][0] != 1 or axes[0][1] <= self.columns or \
                    flat and not known and axes[0][1] <= self.columns * self.lanes:
                return None
        elif self.step != self.rows or self.columns % min(self.lanes, self.columns) or all(
                self.is_in_a_dimension(st, m) for step, n in axes for m, st in self.at_dimensions(n, step)):
            return None
        if flat:
            return None if first % self.lanes or known % self.lanes or first + axes[0][1] > size or \
                known and (size % known or axes[0][1] > known) else (0, size, [(size, first)])
        found = ScratchpadLayout(1, size, self.lanes)._digits_of(axes, first, known)
        return found if found and found[1] == size else None

    def position(self, k):
        """(lane, lane row) of the element the slot orders `k`-th (element)."""
        row, column = divmod(k, self.columns)
        return column % self.lanes, column // self.lanes * self.padded_rows + row

    def strides(self, shape, steps, ends, start, multiple=0, last_column=None):
        """The step in a lane's slot of each axis of a tile of `shape` whose index i is the tensor's element `start` + i
        times `steps`: 0 along an axis that stays on one element, a lane round's along the lane axis, axis 0. None when
        an element at an index below `ends` is not where these steps put it, in the lane the tile holds it in. A `start`
        of None is any multiple of `multiple`, from which the elements reach no column past `last_column` of their row,
        where that is known."""
        columns, lanes, pitch = self.columns, self.lanes, self.padded_rows
        in_one_run = self.rows == 1 or columns == lanes
        if in_one_run:
            multiple = 0 if self.rows == 1 and multiple % columns == 0 else multiple
            columns, pitch = lanes, 1
        first = math.gcd(multiple, columns) % columns if start is None else start % columns
        if first % lanes or (not shape or shape[0] == 1) and self.rows * self.columns != 1:
            return None
        column = columns - (first or columns) if start is None else first
        row = 0 if start is None else self.position(start)[1]
        out, run = [], 1
        for a in reversed(range(len(shape))):
            n, last = shape[a], max(ends[a], 1) - 1
            rows, across = divmod(steps[a], columns)
            if n == 1 or a and last == 0:
                stride = run
            elif a == 0:
                stride = self.rows_per_lane if n <= lanes else pitch
                if last and steps[a] != 1 or n > lanes and max(out, default=0) > stride:
                    return None
                column += last
                row += last // lanes * stride
            else:
                stride = rows + across // lanes * pitch
                if across % lanes:
                    return None
                column += last * across
                row += last * stride
            out.insert(0, stride)
            run = stride * n or run
        column = column if last_column is None else min(column, last_column)
        return out if (in_one_run or column < columns) and row < self.rows_per_lane else None

    def holds(self, shape, strides, start, multiple=0):
        """Whether the whole of a tile whose axes lie `strides` apart in a lane, from element `start` on (None: any
        multiple of `multiple` in a row), lies in the slot, the padding and the last round's idle lanes included."""
        first = self.columns - math.gcd(multiple, self.columns) if start is None else start
        rows = [-(-shape[0] // self.lanes), *shape[1:]]
        return self.position(first)[1] + sum((n - 1) * s for n, s in zip(rows, strides)) < self.rows_per_lane

    def is_cut_short(self, n, column):
        """Whether the lanes a run of `n` elements from `column` on leaves idle in its last lane round hold elements of
        the tensor: an op that writes the run writes those too."""
        end = n % self.lanes if self.columns == self.lanes else column + n
        return n % self.lanes != 0 and end < self.columns

    @property
    def rows_per_lane(self):
        """The elements of one lane's slot, padding included."""
        return _whole_sublanes(self.lane_rounds * self.padded_rows)


def _whole_sublanes(rows):
    return -(-rows // SUBLANES) * SUBLANES


def scratchpad_layout(sizes, strides, lanes):
    """The ScratchpadLayout of a tensor of `sizes` and `strides`, its dimensions taken in memory order and unit ones
    left out; a ValueError for a tensor that is not dense, whose elements its shape does not place."""
    dims = sorted(((st, n) for n, st in zip(sizes, strides) if n != 1), reverse=True)
    dense = 1
    for stride, size in reversed(dims):
        if stride != dense:
            raise ValueError(f"a tensor of sizes {tuple(sizes)} and strides {tuple(strides)} is not dense")
        dense *= size
    columns = dims[-1][1] if dims else 1
    return ScratchpadLayout(dense // columns, columns, lanes)


def argument_symbol(k):
    """The global that is the scratchpad's slot of tensor argument `k`, in every IR and in the ELF."""
    return f"scratchpad_argument{k}"


def scalar_symbol(k):
    """The global that is the scalar instructions' copy of tensor argument `k`, which the scratchpad holds, in every
    IR and in the ELF: its elements in memory order."""
    return f"scalar_argument{k}"


def argument_of_symbol(symbol):
    """The `k` that `symbol` is the argument_symbol or the scalar_symbol of; None for any other name."""
    for prefix in (argument_symbol(""), scalar_symbol("")):
        if symbol.startswith(prefix) and symbol[len(prefix):].isdigit():
            return int(symbol[len(prefix):])
    return None


PROLOGUE = "pytorchsim_prologue"
"""The function a launch runs once before its programs, in every IR and in the ELF, where the kernel has one: it moves
each argument the scalar instructions read from its slot to its scalar_symbol."""


def row_major_strides(sizes):
    """The strides of a dense tensor of `sizes`, its last dimension stepping one element."""
    return tuple(math.prod(sizes[d + 1:]) for d in range(len(sizes)))


def argument_lane_bytes(subtarget, sizes, strides, elem_bytes):
    """A lane's bytes of a tensor the scratchpad holds between kernels: its scratchpad_layout's slot, on a vector
    register's boundary as every slot is."""
    align = subtarget.vlen_bits // 8
    held = scratchpad_layout(sizes, strides, subtarget.vector_lanes).rows_per_lane * elem_bytes
    return -(-held // align) * align


def resident_budget(subtarget):
    """A lane's bytes the tensors kept in the scratchpad may take on `subtarget`: Subtarget.resident_lane_bytes, the
    bank but the share the graph keeps for its kernels' own buffers."""
    return subtarget.resident_lane_bytes


def tile_lane_bytes(dims, elem_bytes, lanes):
    """A lane's bytes of a tile of `dims`, banked across its smallest axis, at most `lanes` of it."""
    return math.prod(dims) * elem_bytes // min(min(dims), lanes)


def fitted(v, lanes):
    """The size the compiler allocates for `v` (pytorchsim-eliminate-unread-padding): `v` itself where it is a
    whole number of lanes past them, else its Triton block."""
    return v if v > lanes and v % lanes == 0 else block(v, lanes)


def block(v, lanes):
    """`v` as a Triton block size: the next power of two, a multiple of `lanes` past them."""
    p = 1 << (int(v) - 1).bit_length()
    return p if p <= lanes else -(-p // lanes) * lanes
