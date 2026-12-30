"""The host target's Target, HostTarget (targets.target() makes it): every pytorchsim op lowered to plain loops over the
host's memory, a scratchpad tile a plain row-major memref of its logical shape (no banks: the accesses of vectorize's
lane and trip loops index a tile's row by trip * lanes + lane) and each DMA a copy done where it is issued. It computes
everything itself, so it has no dialect, no DMA descriptor and no units."""
from ...stage import Stage
from ...common import verify_lowered_ops
from ...common import materialize_scratchpad_buffers
from . import (
    erase_scratchpad_space, legalize_float_types, legalize_vectors, lower_bank_view, lower_convert_layout,
    lower_distributed_reduction, lower_dot, lower_gather, lower_lane_id, lower_math, lower_program_id, lower_reduction,
    lower_runtime_attributes, lower_strided_load, lower_strided_store, lower_transfer, lower_lane_loop_accesses,
    verify_no_extern_ops)


class HostTarget(Stage):
    """The host: one pass per op family in the tpu's order (the layout converts, dots, reductions, lane indexes,
    distributed reductions, gathers, math, program ids, transfers; lower-math first refuses the math the tpu cannot
    compute), the accesses of the lane loops indexed by row after
    them, the scratchpad's memory space erased, the strided accesses after (they address plain memory). PASSES start
    with lower-bank-view, which gives a bank view a tile of its own (a host has no banks), then
    legalize-float-types, which makes every bf16 and fp8 value and tile f32 (the transfers convert), then
    legalize-vectors, which walks each vector loop by chunks of a few host registers, then verify-no-extern-ops,
    which refuses an accelerator's own instruction, then materialize-scratchpad-buffers, which makes the globals the tiles are, and
    lower-runtime-attributes after it reads a gather's index tile from them."""

    CODEGEN = "host"
    PASSES = (lower_bank_view, legalize_float_types, legalize_vectors, verify_no_extern_ops,
              materialize_scratchpad_buffers,
              lower_runtime_attributes, lower_convert_layout, lower_dot, lower_reduction, lower_lane_id, lower_distributed_reduction,
              lower_gather, lower_math, lower_program_id, lower_transfer, lower_lane_loop_accesses,
              erase_scratchpad_space, lower_strided_load, lower_strided_store, verify_lowered_ops)
