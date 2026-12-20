"""The T layer: the passes that reduce 3-target-specific.mlir to the TOG's skeleton (togsim ops, loops and
branches) lower_to_emitc turns into tog.cpp, in the order TO_TOG lists them, each over one TogState."""
from ..passes import dump_name
from . import (build_compute_nodes, encode_units, guard_live_extents, lower_computes, lower_program_ids,
               lower_runtime_attributes, lower_transfers, lower_waits, strip)

SKELETON = (build_compute_nodes, lower_runtime_attributes, lower_computes, lower_transfers, lower_waits, strip,
            guard_live_extents)
TO_TOG = (encode_units, lower_program_ids) + SKELETON


def run(module, state, passes=TO_TOG, emit=None):
    """`passes` over `module` in order; `emit(stem, module)` takes each pass's IR under the stem NN-<name>."""
    for at, p in enumerate(passes, 1):
        p.run(module, state)
        if emit is not None:
            emit(f"{at:02d}-{dump_name(p)}", module)
