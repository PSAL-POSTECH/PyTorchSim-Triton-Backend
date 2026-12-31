"""A lane's scratchpad bytes: where each element of a tensor the scratchpad holds between kernels lies, the size the
compiler allocates for an axis, the bytes of a tile banked across its smallest axis, and the share of a lane a graph
may keep tensors in."""
import math
from typing import NamedTuple

SUBLANES = 8
"""The rows of a tensor in the scratchpad are padded to a multiple of, as XLA pads a tensor's second-last dimension."""


class ScratchpadLayout(NamedTuple):
    """A dense tensor in the scratchpad, by its shape alone: one dimension, `columns` long and `step` elements a step
    in memory, over the `lanes`, one lane round after another."""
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
        """`n` elements, `step` apart in memory, as [(size, step)] innermost first, cut where they leave a dimension
        of the slot, if they go through whole ones of a power of two steps: a tensor walked flat, its rows that lie
        together, the others, then its lanes."""
        together = (self.inner_step, self.inner_step * self.run_rows) if self.inner_step != 1 else ()
        apart = {r // self.step * self.columns * self.step + r % self.step for r in together}
        for run in sorted({*apart, self.step, self.step * self.columns}) if not self.in_memory_order else ():
            if 0 < step < run < n * step and n * step % run == 0 and math.log2(run / step).is_integer():
                return [(run // step, step), *self.at_dimensions(n * step // run, run)]
        return [(n, step)]

    def runs_over_rows(self, step, n):
        """Whether `n` steps of whole lane rounds go on from one row of the slot into the next, and end with a row."""
        return self.step == 1 and 0 < step < self.columns and step % self.lanes == 0 == self.columns % step and \
            step * n > self.columns and step * n % self.columns == 0

    def position(self, k):
        """(lane, lane row) of the element the slot orders `k`-th (element)."""
        row, column = divmod(k, self.columns)
        return column % self.lanes, column // self.lanes * self.padded_rows + row

    @property
    def rows_per_lane(self):
        """The elements of one lane's slot, padding included."""
        return _whole_sublanes(self.lane_rounds * self.padded_rows)


def _whole_sublanes(rows):
    return -(-rows // SUBLANES) * SUBLANES


DOT, CALL = "dot", "call"
"""What lays a tensor out: a dot of the graph that makes it, through ops element by element or not; or a kernel of the
whole operation, an attention, that takes it or makes it as it is."""


def scratchpad_layout(sizes, strides, lanes, laid_by=""):
    """The ScratchpadLayout of a tensor of `sizes` and `strides`, its dimensions taken in memory order and unit ones
    left out: over the lanes the one that leaves the smallest slot, of those that tie the last, as XLA lays out a
    parameter, or the longest of a tensor `laid_by` a DOT, as XLA lays out a convolution's output."""
    dims = sorted(((st, n) for n, st in zip(sizes, strides) if n != 1), reverse=True)
    dense = 1
    for stride, size in reversed(dims):
        if stride != dense:
            raise ValueError(f"a tensor of sizes {tuple(sizes)} and strides {tuple(strides)} is not dense")
        dense *= size
    called = [(n, st) for n, st in zip(sizes, strides) if n != 1]
    if laid_by == CALL and len(called) > 1:
        *_, (inner, row), (n, st) = called
        inner_step = row // n if row > st else row
        return ScratchpadLayout(dense // n, n, lanes, st, *((inner, inner_step) if inner_step != 1 else (0, 1)))
    held = [ScratchpadLayout(dense // n, n, lanes, st, *_rows_together([n for s, n in dims if s != st]))
            for st, n in reversed(dims)] or [ScratchpadLayout(1, 1, lanes)]
    return min(held, key=lambda at: (at.rows_per_lane, -at.columns if laid_by == DOT else 0))


def _rows_together(sizes):
    """(inner_rows, inner_step) of the ScratchpadLayout whose row dimensions are `sizes`, in memory order."""
    at = max((d for d, n in enumerate(sizes) if n >= SUBLANES), default=len(sizes) - 1)
    step = math.prod(sizes[at + 1:])
    return (sizes[at], step) if step != 1 else (0, 1)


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


def argument_lane_bytes(subtarget, sizes, strides, elem_bytes, laid_by=""):
    """A lane's bytes of a tensor the scratchpad holds between kernels: its scratchpad_layout's slot, on a vector
    register's boundary as every slot is."""
    align = subtarget.vlen_bits // 8
    held = scratchpad_layout(sizes, strides, subtarget.vector_lanes, laid_by).rows_per_lane * elem_bytes
    return -(-held // align) * align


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
