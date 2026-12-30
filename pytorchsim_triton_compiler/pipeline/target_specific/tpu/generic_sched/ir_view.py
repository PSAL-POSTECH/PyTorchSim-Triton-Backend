"""ir_view: how the unit scheduler reads the IR -- which ops are unit instructions, a buffer's root, the form of an
access. The reading is schedule_unit_instructions' own (its merges, rebases and hoists read the IR the same way); what
is added here is which ops are unit instructions to the scheduler: the ops to_vcix writes as an instruction of a unit
(to_vcix.INSTRUCTIONS) and the instructions themselves, not an op to_vcix writes as an instruction of the core
(pytorchsim_tpu.fp8.convert, Zvfofp8min's)."""
import functools

from ..schedule_unit_instructions import (  # noqa: F401
    _access_form, _driving_blocks, _forward_stores, _hoist_invariants, _merge_repeats, _root, _scalar)


@functools.lru_cache(maxsize=None)
def _unit_ops():
    from ..to_vcix import INSTRUCTIONS
    return frozenset(INSTRUCTIONS)


def _is_vcix(op):
    """Whether `op` is a unit instruction: a vcix op, or a unit op to_vcix writes as one (to_vcix.INSTRUCTIONS)."""
    return op.name.split(".", 1)[0] == "vcix" or op.name in _unit_ops()
