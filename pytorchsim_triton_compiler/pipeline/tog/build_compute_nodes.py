"""togsim-build-compute-nodes: the TogBuilder's loop, DMA and compute nodes of the kernel, every compute node's
tile id stamped on its ops, and the IR so stamped written to `state.stamped`."""
from ...support.ir_utils import write_atomic
from ..target_independent.mark_runtime_attributes import refuse_unrecorded
from .tog_builder import TogBuilder, _build, _find_kernel, stamp_tile_ids


def run(module, state, **_):
    refuse_unrecorded(module)
    builder = TogBuilder()
    _build(module, builder)
    func_op = _find_kernel(module)
    if func_op is None:
        raise RuntimeError("no @kernel found")
    stamp_tile_ids(builder)
    if state.stamped is not None:
        write_atomic(state.stamped, str(module))
        if state.when_stamped is not None:
            state.when_stamped(module, builder)
    state.builder, state.block = builder, func_op.regions[0].blocks[0]
