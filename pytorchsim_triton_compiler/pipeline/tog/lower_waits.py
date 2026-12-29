"""togsim-lower-waits: each wait as a togsim.memory_barrier: the TOG waits every load that signaled its semaphore since its
last wait; none for a wait the TOG does not state (place_barriers)."""
from ...dialect.pytorchsim import RECORD_WAIT, ops_named
from ...dialect import togsim as ts
from .tog_builder import NOT_STATED, ir


def run(module, state, **_):
    for op in ops_named(state.block.owner, RECORD_WAIT):
        if NOT_STATED not in op.attributes:
            ir.Operation.create(ts.MEMORY_BAR, results=[], operands=[op.opview.semaphore],
                                loc=ir.Location.unknown(module.context), ip=ir.InsertionPoint(op))
        state.originals.append(op)
