"""A lane's scratchpad bytes of a buffer kept on chip: the size the compiler allocates for an axis, the bytes
of a tile banked across its smallest axis, and the share of a lane a graph may keep buffers in."""
import math


def resident_lane_bytes(subtarget, shape, elem_bytes):
    """A lane's bytes of a tensor of `shape` held whole: each axis but a unit one `fitted`, banked across the
    smallest (tile_lane_bytes)."""
    dims = [fitted(d, subtarget.vector_lanes) for d in shape if d > 1] or [1]
    return tile_lane_bytes(dims, elem_bytes, subtarget.vector_lanes)


def resident_budget(subtarget):
    """A lane's bytes a buffer kept on chip may take on `subtarget`: Subtarget.resident_lane_bytes, the bank
    but the share the graph keeps for its kernels' own buffers."""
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
