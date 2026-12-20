"""The tpu target's Target, TpuTarget (targets.target() makes it): the TPU's units each in a module of this
package; to_vcix, the last pass, encodes their ops as VCIX instructions."""
from . import pytorchsim_tpu
from ..compiler import Target
from ...passes.analysis import verify_scratchpad_containment
from . import (
    xlu, legalize_float_types, legalize_transfers, legalize_vectors, lower_bank_view, lower_convert_layout, lower_dma,
    lower_distributed_reduction, lower_gather, lower_dot, lower_lane_broadcast, lower_lane_id, lower_math, lower_step,
    lower_program_id, lower_reduction, lower_strided_load, lower_strided_store, lower_transfer, lower_wait,
    schedule_mxu_stream, schedule_vpu_stream, to_vcix)


class TpuTarget(Target):
    """The TPU: the 20-slot descriptor DMA, the XLU's moves, the MXU, SFU, lane-index unit and XLU rules, the
    MXU's and EUP's schedules. LOWER_PASSES: one rule per op family of the units, the layout converts onto the
    XLU first, the reductions folded after the dots (which read the ones they take to the pops), the lane index, a lane value's
    broadcast (vrgather) and vector.step (vid.v), the math functions and the program ids last, then the transfers' waits and their cut to the descriptor's axes, then the MXU's and EUP's schedules, then the 8-bit floats' converts and storage as the vector
    unit has them, then every access bounded in its buffer's slot and each strided access, still an op for the check, as the
    togsim.access record of its buffer and the vector unit's strided intrinsic, then each transfer left as the TOG's record holding the DMA written for it and each wait as its record, then the unit
    ops written as VCIX."""

    LOWER_PASSES = (lower_convert_layout, lower_dot, lower_reduction, lower_lane_id,
                    lower_lane_broadcast, lower_step, lower_distributed_reduction, lower_gather, lower_math,
                    lower_bank_view, lower_program_id, legalize_transfers, schedule_mxu_stream,
                    schedule_vpu_stream, legalize_float_types, verify_scratchpad_containment, lower_strided_load,
                    lower_strided_store, lower_transfer, lower_wait, to_vcix)

    @property
    def TO_CUSTOM(self):
        """The layer: the vector widths, then LOWER_PASSES."""
        from ...passes import lower
        return (legalize_vectors, lower.TARGET_LOWER)

    DMA_DIMS = lower_dma.DMA_DIMS
    INDEX_KEY = lower_dma.INDEX_KEY
    DIALECT = pytorchsim_tpu.DIALECT

    def read_bank(self, module, source, lane, offset, subtarget):
        return lower_dma.read_bank(source, lane, offset, subtarget)

    def insn(self, func7, rs1, rs2):
        return lower_dma.insn(func7, rs1, rs2)

    def sram_footprints(self, op, vectorlane, interval_of):
        return lower_dma.sram_footprints(op, vectorlane, interval_of)

    def max_lmul(self, loop):
        return lower_math.max_lmul(loop)

