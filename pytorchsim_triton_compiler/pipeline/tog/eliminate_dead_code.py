"""togsim-eliminate-dead-code: MLIR's remove-dead-values drops what no call of the TOG and no loop or branch around one
needs, a value that loops and branches only hand on too. Refuses a togsim.data_value it leaves: the TOG is computed from
data, and no runtime attribute records it."""
from mlir.passmanager import PassManager

from ...dialect import togsim as ts
from ...dialect.pytorchsim import ops_named
from .tog_builder import _find_kernel, ir

PIPELINE = "func.func(lower-affine,remove-dead-values)"
"""remove-dead-values takes an iter_arg off by its loop's canonicalization, which scf.for has and affine.for has not."""


def run(module, state, **_):
    PassManager.parse(PIPELINE, module.context).run(_find_kernel(module).operation)
    kernel = _find_kernel(module).operation
    state.block = kernel.regions[0].blocks[0]
    left = ops_named(kernel, ts.DATA_VALUE)
    if left:
        reader = str(next(iter(left[0].results[0].uses)).owner).splitlines()[0][:160]
        raise RuntimeError(f"the TOG needs what {ir.StringAttr(left[0].attributes['maker']).value} gives at "
                           f"{left[0].location} for {reader}: it rests on the run's data, and no runtime attribute "
                           f"records it")
