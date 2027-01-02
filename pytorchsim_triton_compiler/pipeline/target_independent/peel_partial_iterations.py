"""pytorchsim-peel-partial-iterations: the last iteration of a loop whose step does not divide its range, as ops after
the loop. What a mask on the range leaves of a tile varies in such a loop; now it is the whole tile in the loop and a
constant part of it after the loop, which resolve_masks states as such."""

from ...support.ir_utils import funcs, inherit_num_stages, loop_bounds, name_of, trip_count, walk
from .fuse_elementwise_ops import peel_last_dots

FORBIDS = ()


def run(module, **_opts):
    from mlir.passmanager import PassManager

    for f in funcs(module):
        inherit_num_stages(f.operation)
    partial = [loop for f in funcs(module) for loop in walk(f.operation)
               if name_of(loop) == "scf.for" and _ends_in_a_partial_iteration(loop)]
    for loop in partial:
        peel_last_dots(loop)
    if partial:
        PassManager.parse("builtin.module(func.func(canonicalize,cse))").run(module.operation)
    return module


def _ends_in_a_partial_iteration(loop):
    """Whether `loop`, of constant bounds, makes two trips or more and the last one runs past its end."""
    lower, upper, step = loop_bounds(loop)
    return (trip_count(loop) or 0) > 1 and (upper - lower) % step != 0
