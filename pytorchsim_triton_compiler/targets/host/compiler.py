"""The host target's Target, HostTarget (targets.target() makes it): every pytorchsim op lowered to plain loops over the
host's memory, the scratchpad a plain array and each DMA a copy done where it is issued. It computes everything itself, so
it has no dialect, no DMA descriptor and no units."""
from ..compiler import Target
from . import (
    legalize_float_types, lower_convert_layout, lower_distributed_reduction, lower_dot, lower_gather, lower_lane_id,
    lower_math, lower_program_id, lower_reduction, lower_strided_load, lower_strided_store, lower_transfer,
    scratchpad, spad_to_host_memory)


class HostTarget(Target):
    """The host: one pass per op family in the tpu's order (the layout converts, dots, reductions, lane indexes,
    distributed reductions, gathers, math, program ids, transfers), the scratchpad's memory space after them, the
    strided accesses after (they are addressed in the flat memory it makes), then the bf16 and fp8 values widened to
    f32 where they are read. TO_CUSTOM starts with the two common passes the host's own need first:
    materialize-scratchpad-buffers makes the globals the flat memory is laid out over (scratchpad.root_global), and
    lower-runtime-attributes after it reads a gather's index tile from them."""

    CODEGEN = "host"
    LOWER_PASSES = (lower_convert_layout, lower_dot, lower_reduction, lower_lane_id, lower_distributed_reduction,
                    lower_gather, lower_math, lower_program_id, lower_transfer, spad_to_host_memory,
                    lower_strided_load, lower_strided_store, legalize_float_types)

    def read_bank(self, module, source, lane, offset, subtarget):
        return scratchpad.read_bank(module, source, lane, offset, subtarget.vector_lanes)

    @property
    def TO_CUSTOM(self):
        from ...passes import lower
        from ...passes.transforms import lower_runtime_attributes, materialize_scratchpad_buffers
        return (materialize_scratchpad_buffers, lower_runtime_attributes, lower.TARGET_LOWER)
