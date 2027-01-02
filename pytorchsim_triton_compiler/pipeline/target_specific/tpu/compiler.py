"""The tpu target's Stage, TpuTarget (targets.target() makes it): the TPU's units each in a module of this
package; to_vcix, the last pass, encodes their ops as VCIX instructions."""
from ...stage import Stage
from ...common import verify_lowered_ops, verify_scratchpad_containment
from ....support import matmul
from mlir.ir import ArrayAttr, StringAttr  # noqa: E402
from ....support.ir_utils import elem_bits, walk
from . import (
    fill_scalar_memory, hoist_invariant_loads, legalize_float_types, legalize_transfers, legalize_vectors,
    lower_bank_view, lower_convert_layout, lower_distributed_reduction, lower_divide, lower_gather, lower_dot,
    lower_lane_broadcast, lower_lane_id, lower_math, lower_step, merge_dot_depths, narrow_index_vectors, pipeline_loops,
    lower_program_id, lower_reduction, lower_strided_load, lower_strided_store, lower_transfer, lower_wait,
    scalarize_index_vectors, schedule_unit_instructions, to_vcix)


class TpuTarget(Stage):
    """The TPU: the 20-slot descriptor DMA, the XLU's moves, the MXU, SFU, lane-index unit and XLU rules, the units'
    instruction schedule. PASSES: the folds over the lanes first, then the 8-bit floats' converts as the machine has them and their storage as i8,
    the index vectors as narrow as they are read, then the vector widths, then the dots of few K side by side
    on the lanes, then one rule per op family of the units, the layout converts onto the XLU first, the reductions
    folded after the dots (which read the ones they take to
    the pops), what of an index vector is one value a scalar, the lane index, the divides and square roots of a
    vector unit that has none, a lane value's broadcast (vrgather) and vector.step (vid.v), the math functions
    (refusing the math the base ISA has no instruction for) and the program ids last, then the transfers' waits and
    their cut to the descriptor's axes, then the loops that load tiles pipelined, then every block's instructions
    scheduled on the units, then every access bounded in its buffer's slot and each strided access, still an op for
    the check, as the togsim.access record of its buffer and the vector unit's strided intrinsic, then each transfer
    left as the TOG's record holding the DMA written for it and each wait as its record, those of the prologue that
    fills the scalar instructions' memory too, then the unit ops written as VCIX."""

    PASSES = (lower_distributed_reduction, legalize_float_types, narrow_index_vectors, legalize_vectors, hoist_invariant_loads,
              merge_dot_depths, lower_convert_layout, lower_dot, lower_reduction, scalarize_index_vectors,
              lower_lane_id, lower_divide,
              lower_lane_broadcast, lower_step, lower_gather, lower_math,
              lower_bank_view, lower_program_id, legalize_transfers, pipeline_loops, schedule_unit_instructions,
              verify_scratchpad_containment, lower_strided_load,
              lower_strided_store, fill_scalar_memory, lower_transfer, lower_wait, to_vcix, verify_lowered_ops)

    CODEGEN = "riscv"

    def dot_rows(self, elem):
        from ....contract import machine
        return machine.VLEN_BITS // elem_bits(elem)

    def run(self, ctx):
        """the loops a dot left beside it are logged, each with why (kept_apart)"""
        for o in walk(ctx.module.operation):
            if matmul.KEPT_APART in o.attributes:
                for why in ArrayAttr(o.attributes[matmul.KEPT_APART]):
                    ctx.log(f"[target-specific] {matmul.KEPT_APART}: {StringAttr(why).value}")
                del o.attributes[matmul.KEPT_APART]
