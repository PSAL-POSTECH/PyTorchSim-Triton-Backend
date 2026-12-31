"""A lane's scratchpad bytes: where each element of a tensor the scratchpad holds between kernels lies, the size the
compiler allocates for an axis, the bytes of a tile banked across its smallest axis, and the share of a lane a graph
may keep tensors in."""
import math
from typing import NamedTuple

SUBLANES = 8
"""The rows of a tensor in the scratchpad are padded to a multiple of, as XLA pads a tensor's second-last dimension."""


class ScratchpadLayout(NamedTuple):
    """A dense tensor in the scratchpad, by its shape alone: its last dimension, `columns` long, over the `lanes`,
    one lane round after another; a lane holds each round's `rows` (every other dimension, in memory order) in turn."""
    rows: int
    columns: int
    lanes: int

    @property
    def lane_rounds(self):
        return -(-self.columns // self.lanes)

    @property
    def padded_rows(self):
        """The rows a lane round takes, padding included; a tensor of one row has none, its lane rounds are
        contiguous."""
        return self.rows if self.rows == 1 else _whole_sublanes(self.rows)

    def position(self, element):
        """(lane, lane row) of `element`, the tensor's element numbered in memory order."""
        row, column = divmod(element, self.columns)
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

    def holds(self, shape, strides, start, multiple=0, farthest=0):
        """Whether the whole of a tile whose axes lie `strides` apart in a lane, from element `start` on (None: any
        multiple of `multiple` up to `farthest`), lies in the slot, the padding and the last round's idle lanes
        included."""
        first = self.columns - math.gcd(multiple, self.columns) if start is None else start
        last = farthest // self.columns if start is None else 0
        rows = [-(-shape[0] // self.lanes), *shape[1:]]
        return self.position(first)[1] + last + sum((n - 1) * s for n, s in zip(rows, strides)) < self.rows_per_lane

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
