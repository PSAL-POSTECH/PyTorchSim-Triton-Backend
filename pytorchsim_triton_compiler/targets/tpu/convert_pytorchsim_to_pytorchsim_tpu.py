"""convert-pytorchsim-to-pytorchsim-tpu: every pytorchsim op the TPU computes on its own units, written as
their ops (pytorchsim_tpu) by one rule module an op family, in order: the MXU's dots (lower_matmul), the SFU's
and lane-index unit's functions (lower_vector_functions), the XLU's reductions (lower_distributed_reduction),
gathers (lower_gather) and moves (lower_xlu_moves), then a round, clamp and cast as one rounding convert
(lower_round_convert), an E4M3FN to and from f32 as the v6e converts (lower_fp8_convert), and the Misc unit's
minimum and maximum (lower_extremes), last so that it takes those the rules before made too."""
from ...passes.lower import ops_held
from . import (lower_distributed_reduction, lower_extremes, lower_fp8_convert, lower_gather, lower_matmul,
               lower_round_convert, lower_vector_functions, lower_xlu_moves)

RULES = (lower_matmul, lower_vector_functions, lower_distributed_reduction, lower_gather, lower_xlu_moves,
         lower_round_convert, lower_fp8_convert, lower_extremes)


SHARED_GROUP = 4
"""The registers one push or pop takes at most in a module whose dots and cross-lane moves are in flight at once
(schedule_vpu_blocks): of the 32, a group of eight is seldom free together, and the result it is for waits."""


def run(module, **opts):
    """Each rule in RULES, in order, that has one of its MARKERS in the module when its turn comes; the
    ops held are read again only after a rule ran."""
    held = ops_held(module)
    if not (held.isdisjoint(lower_matmul.MARKERS) or
            held.isdisjoint((*lower_xlu_moves.MARKERS, *lower_gather.MARKERS))):
        opts["lmul"] = min(opts.get("lmul") or SHARED_GROUP, SHARED_GROUP)
    for rule in RULES:
        if not held.isdisjoint(rule.MARKERS):
            rule.run(module, **opts)
            held = ops_held(module)
    return module
