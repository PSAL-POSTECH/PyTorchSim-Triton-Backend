"""The host target's Target, HostTarget (targets.target() makes it): every pytorchsim op lowered to plain loops over the
host's memory, the scratchpad a plain array and each DMA a copy done where it is issued. It computes everything itself, so
it has no dialect, no DMA descriptor and no units."""
from ...driver.stage import Stage
from ...passes.analysis import verify_lowered_ops
from ...passes.transforms import materialize_scratchpad_buffers
from . import (
    legalize_float_types, lower_convert_layout, lower_distributed_reduction, lower_dot, lower_gather, lower_lane_id,
    lower_math, lower_program_id, lower_reduction, lower_runtime_attributes, lower_strided_load, lower_strided_store,
    lower_transfer, spad_to_host_memory)


class HostTarget(Stage):
    """The host: one pass per op family in the tpu's order (the layout converts, dots, reductions, lane indexes,
    distributed reductions, gathers, math, program ids, transfers), the scratchpad's memory space after them, the
    strided accesses after (they are addressed in the flat memory it makes), then the bf16 and fp8 values widened to
    f32 where they are read. PASSES start with materialize-scratchpad-buffers, which makes the globals the flat memory is laid out over
    (scratchpad.root_global), and lower-runtime-attributes after it reads a gather's index tile from them."""

    CODEGEN = "host"
    PASSES = (materialize_scratchpad_buffers, lower_runtime_attributes, lower_convert_layout, lower_dot, lower_reduction,
              lower_lane_id, lower_distributed_reduction, lower_gather, lower_math, lower_program_id, lower_transfer,
              spad_to_host_memory, lower_strided_load, lower_strided_store, legalize_float_types,
              verify_lowered_ops)
