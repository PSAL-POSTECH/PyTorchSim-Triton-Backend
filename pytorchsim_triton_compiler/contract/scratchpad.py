"""A lane's scratchpad bytes: where each element of a tensor the scratchpad holds between kernels lies, the size the
compiler allocates for an axis, the bytes of a tile banked across its smallest axis, and the share of a lane a graph
may keep tensors in."""
import math
from typing import NamedTuple

SUBLANES = 8
"""The rows of a tensor in the scratchpad are padded to a multiple of, as XLA pads a tensor's second-last dimension."""


class ScratchpadLayout(NamedTuple):
    """A dense tensor in the scratchpad, by its shape alone: one dimension, `columns` long and `step` elements a step in
    memory, over the `lanes`, one lane round after another; a lane holds each round's `rows` (every other dimension, in
    memory order) in turn."""
    rows: int
    columns: int
    lanes: int
    step: int = 1

    @property
    def lane_rounds(self):
        return -(-self.columns // self.lanes)

    @property
    def padded_rows(self):
        """The rows a lane round takes, padding included; a tensor of one row has none, its lane rounds are
        contiguous."""
        return self.rows if self.rows == 1 else _whole_sublanes(self.rows)

    def element(self, k):
        """The tensor's element `k`, numbered in memory order, in the order of the slot: a row of `columns` after another."""
        outer, k = divmod(k, self.columns * self.step)
        column, row = divmod(k, self.step)
        return (outer * self.step + row) * self.columns + column

    def is_in_a_dimension(self, step, n):
        """Whether `n` elements, `step` apart in memory, are as evenly apart in the order of the slot: a run past the
        end of a dimension is not."""
        return self.step == 1 or step >= 0 and self.element(step * (n - 1)) == self.element(step) * (n - 1)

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


def scratchpad_layout(sizes, strides, lanes, readers=()):
    """The ScratchpadLayout of a tensor of `sizes` and `strides`, its dimensions taken in memory order and unit ones
    left out: the last over the lanes, but in a matrix the one that leaves the smallest slot, the last of those that tie:
    XLA lays f32[1024,3420] out {0,1}, f32[1024,3584] {1,0} and bf16[1,16,1024,32], a query's part, {3,2,1,0}. Of two
    that tie the first where one of the `readers` (Arg.readers) folds elements of the last that are no whole lane rounds:
    bf16[1024,64,256] {0,2,1}, of whose last dimension a sum takes 192. A ValueError for a tensor that is not dense."""
    dims = sorted(((st, n) for n, st in zip(sizes, strides) if n != 1), reverse=True)
    dense = 1
    for stride, size in reversed(dims):
        if stride != dense:
            raise ValueError(f"a tensor of sizes {tuple(sizes)} and strides {tuple(strides)} is not dense")
        dense *= size
    held = [ScratchpadLayout(dense // n, n, lanes, st) for st, n in reversed(dims)] or [ScratchpadLayout(1, 1, lanes)]
    if len(held) == 2 and held[0].rows_per_lane == held[1].rows_per_lane and any(
            abs(step) < held[0].columns and n % lanes for r in readers for n, step in r["reduced"]):
        return held[1]
    return held[0] if len(held) > 2 else min(held, key=lambda at: at.rows_per_lane)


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
