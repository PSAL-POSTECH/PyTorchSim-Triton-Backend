"""The host target's Target, HostTarget (targets.target() makes it): every pytorchsim op lowered to plain loops over the
host's memory, the scratchpad a plain array and each DMA a copy done where it is issued. It computes everything itself, so
it has no dialect, no DMA descriptor and no units."""
from ..compiler import Target
from . import (
    lower_convert, lower_dma, lower_gather, lower_lane_id, lower_matmul, lower_reduction, spad_to_host_memory)


class HostTarget(Target):
    """The host: one pass per op family, the scratchpad's memory space last. TO_CUSTOM starts with the two common passes
    the host's own need first: lower-runtime-attributes makes a gather's index snapshot a transfer and reads the
    scratchpad, and materialize-scratchpad-buffers makes the globals the flat memory is laid out over (scratchpad.root_global)."""

    CODEGEN = "host"
    LOWER_PASSES = (lower_dma, lower_matmul, lower_reduction, lower_convert, lower_gather, lower_lane_id,
                    spad_to_host_memory)

    @property
    def TO_CUSTOM(self):
        from ...passes import lower
        from ...passes.transforms import lower_runtime_attributes, materialize_scratchpad_buffers
        return (lower_runtime_attributes, materialize_scratchpad_buffers, lower.TARGET_LOWER)
