"""togsim-lower-waits: each wait on the loads of a semaphore as a togsim.memory_barrier; a store's wait, and
the waits only an on-chip transfer or a fill chunk signals, are not lowered."""
from ...dialect.pytorchsim import RECORD_TRANSFER, RECORD_WAIT, is_load
from ...support.ir_utils import const_int
from ...dialect import togsim as ts
from ...support.ir_utils import walk_ops
from .tog_builder import ir

TRANSFER, WAIT = RECORD_TRANSFER, RECORD_WAIT


def _build_memory_bar(ctx, anchor_op, semaphore):
    """A barrier on `semaphore`: the TOG waits every load that signaled `semaphore` since its last wait."""
    ir.Operation.create(
        ts.MEMORY_BAR, results=[], operands=[semaphore],
        loc=ir.Location.unknown(ctx), ip=ir.InsertionPoint(anchor_op))


def _signalled_by(semaphore):
    """For each transfer that signals `semaphore`, whether it is a load."""
    loads = set()
    for use in semaphore.uses:
        user = use.owner
        if user.name == TRANSFER and user.operation.opview.semaphore == semaphore:
            loads.add(is_load(user))
    return loads


def _build_one_wait(ctx, op):
    """A barrier for a load wait; a store wait is not lowered and returns False."""
    wait = op.operation.opview
    loads = _signalled_by(wait.semaphore)
    if loads == {False}:
        return False
    if False in loads:
        raise RuntimeError(f"a wait's semaphore is signalled by a load and a store at once: {op}")
    if const_int(wait.amount) is None:
        raise RuntimeError(f"a wait whose amount is not a constant cannot be stated in a TOG: {op}")
    _build_memory_bar(ctx, op, wait.semaphore)
    return True


def _signalled_only_by(semaphore, loads):
    """Whether every transfer that signals `semaphore` is one of `loads` (and one does)."""
    users = [u.owner for u in semaphore.uses if u.owner.name == TRANSFER and u.owner.operation.opview.semaphore == semaphore]
    return bool(users) and all(u.operation in loads for u in users)


def run(module, state, **_):
    for op in list(walk_ops(state.block)):
        if op.operation.name == WAIT:
            if not _signalled_only_by(op.operation.opview.semaphore, state.unsignalled):
                _build_one_wait(module.context, op)
            state.originals.append(op)
