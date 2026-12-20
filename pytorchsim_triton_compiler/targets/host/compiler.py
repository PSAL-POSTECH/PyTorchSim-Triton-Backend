"""The host target's Target, HostTarget (targets.target() makes it): every pytorchsim op lowered to plain loops over the
host's memory, the scratchpad a plain array and each DMA a copy done where it is issued. It computes everything itself, so
it has no dialect, no DMA descriptor and no units."""
from ..compiler import Target
from . import (
    lower_convert_layout, lower_distributed_reduction, lower_dot, lower_gather, lower_lane_id, lower_math,
    lower_reduction, lower_strided_load, lower_strided_store, lower_transfer, spad_to_host_memory)


class HostTarget(Target):
    """The host: one pass per op, the scratchpad's memory space after them, the strided accesses last (they are
    addressed in the flat memory it makes). TO_CUSTOM starts with the two common passes the host's own need first:
    lower-runtime-attributes makes a gather's index snapshot a transfer and reads the scratchpad, and
    materialize-scratchpad-buffers makes the globals the flat memory is laid out over (scratchpad.root_global)."""

    CODEGEN = "host"
    LOWER_PASSES = (lower_transfer, lower_dot, lower_distributed_reduction, lower_reduction, lower_convert_layout,
                    lower_gather, lower_lane_id, lower_math, spad_to_host_memory,
                    lower_strided_load, lower_strided_store)

    @property
    def TO_CUSTOM(self):
        from ...passes import lower
        from ...passes.transforms import lower_runtime_attributes, materialize_scratchpad_buffers
        return (lower_runtime_attributes, materialize_scratchpad_buffers, lower.TARGET_LOWER)
