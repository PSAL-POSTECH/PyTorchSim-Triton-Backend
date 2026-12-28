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
