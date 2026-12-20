"""The tpu target's Target, TpuTarget (targets.target() makes it): the TPU's units each in a module of this
package; to_vcix encodes their ops as VCIX instructions."""
from . import pytorchsim_tpu
from ..compiler import Target
from . import (
    xlu, legalize_transfers, lower_broadcasts, lower_convert_layout, lower_dma, lower_distributed_reduction,
    lower_gather, lower_dot, lower_lane_id, lower_math, lower_packed_access, lower_selects, schedule_mxu_stream,
    schedule_vpu_stream, to_vcix)


class TpuTarget(Target):
    """The TPU: the 20-slot descriptor DMA, the XLU's moves, the MXU, SFU, lane-index unit and XLU rules, the
    MXU's and EUP's schedules. LOWER_PASSES: one rule per op family of the units, the layout converts onto the
    XLU first, the selects, broadcasts and bf16 accesses made fit for them (before the lane number, which the
    selects read) and the math functions last, then the transfers' waits and their cut to the descriptor's axes,
    then the MXU's and EUP's schedules."""

    LOWER_PASSES = (lower_convert_layout, lower_dot, lower_selects, lower_broadcasts, lower_lane_id,
                    lower_packed_access, lower_distributed_reduction, lower_gather, lower_math, legalize_transfers,
                    schedule_mxu_stream, schedule_vpu_stream)

    @property
    def TO_CUSTOM(self):
        """The layer: the vector widths, then LOWER_PASSES."""
        from ...passes import lower
        from ...passes.transforms import legalize_vectors
        return (legalize_vectors, lower.TARGET_LOWER)

    DMA_DIMS = lower_dma.DMA_DIMS
    INDEX_KEY = lower_dma.INDEX_KEY
    TO_VCIX = to_vcix.TO_VCIX
    DIALECT = pytorchsim_tpu.DIALECT

    def lower_transfers(self, module, transfers, vectorlane):
        lower_dma.lower_transfers(module, transfers, vectorlane)

    def insn(self, func7, rs1, rs2):
        return lower_dma.insn(func7, rs1, rs2)

    def walk(self, op, vectorlane):
        return lower_dma.walk(op, vectorlane)

    def sram_footprints(self, op, vectorlane, interval_of):
        return lower_dma.sram_footprints(op, vectorlane, interval_of)

    def max_lmul(self, loop):
        return lower_math.max_lmul(loop)

