"""togsim-guard-live-extents: a sized DMA runs under `if` its sizes are positive, a barrier that may stand where no load on
its semaphore ran since the last barrier under `if` one did, whichever loop trips the two are of."""
from ...support.carried_buffers import get_reaching_values
from ...support.ir_utils import const_int
from ...dialect import togsim as ts
from ...support.ir_utils import BRANCH_OPS, attr_i64_array, attr_int, walk_ops
from .tog_builder import ir


def _guard_with_if(op, condition):
    """`op` moved under `if condition`, made where `op` was; the scf.if."""
    from mlir.dialects import scf
    with ir.InsertionPoint(op), ir.Location.unknown():
        guard = scf.IfOp(condition)
    with ir.InsertionPoint(guard.then_block), ir.Location.unknown():
        end = scf.YieldOp([])
    op.move_before(end.operation)
    return guard


def _get_slots(semaphore):
    """The constants `semaphore` may be: one, or each a loop hands on in turn."""
    return {const_int(v) for v in get_reaching_values(semaphore)}


def _guard_live_sizes(block):
    """Each DMA whose sizes may be 0 under `if` they are positive; the semaphores the loads among them signal."""
    from mlir.dialects import arith
    idx, semaphores = ir.IndexType.get(), set()
    for op in [o.operation for o in walk_ops(block)]:
        if op.name != ts.DMA or ts.ATTR_DYN_DIMS not in op.attributes:
            continue
        dyn = list(op.operands)[2:2 + len(attr_i64_array(op, ts.ATTR_DYN_DIMS))]
        if all((const_int(e) or 0) > 0 for e in dyn):
            continue
        with ir.InsertionPoint(op), ir.Location.unknown():
            zero = arith.ConstantOp(idx, ir.IntegerAttr.get(idx, 0)).result
            cond = None
            for e in dyn:
                c = arith.CmpIOp(arith.CmpIPredicate.sgt, e, zero).result
                cond = c if cond is None else arith.AndIOp(cond, c).result
        _guard_with_if(op, cond)
        if attr_int(op, ts.ATTR_DIR) == ts.DIR_LOAD:
            semaphores.update(_get_slots(op.operands[1]))
    return semaphores


def _find_unloaded(block, loaded, found):
    """The semaphores a load has surely signalled since their last barrier, after `block`, entered with `loaded`; in
    `found`, those of the barriers on others. A semaphore a loop hands on counts for no load, and is not looked for."""
    for op in [o.operation for o in block.operations]:
        if op.name == ts.DMA and attr_int(op, ts.ATTR_DIR) == ts.DIR_LOAD:
            slots = _get_slots(op.operands[1])
            loaded |= slots if len(slots) == 1 else set()
        elif op.name == ts.MEMORY_BAR:
            slots = _get_slots(op.operands[0])
            if len(slots) == 1:
                found |= slots - loaded
            loaded -= slots
        elif op.regions and op.name in BRANCH_OPS:
            arms = [_find_unloaded(b, loaded, found) for r in op.regions for b in r.blocks]
            if any(not list(r.blocks) for r in op.regions):
                arms.append(loaded)
            loaded = frozenset.intersection(*arms)
        elif op.regions:
            bodies = [b for r in op.regions for b in r.blocks]
            while True:
                after = frozenset.intersection(loaded, *[_find_unloaded(b, loaded, set()) for b in bodies])
                if after == loaded:
                    break
                loaded = after
            for b in bodies:
                _find_unloaded(b, loaded, found)
    return loaded


def _guard_barriers(block, semaphores):
    """Each barrier on one of `semaphores` under `if` its flag, at its semaphore in an array of the program: false at
    entry, set by each load that runs, cleared by the barrier."""
    from mlir.dialects import arith
    i1 = ir.IntegerType.get_signless(1)
    ctx = block.owner.context
    lvalue = ir.Type.parse("!emitc.lvalue<i1>", ctx)
    ops = [o.operation for o in walk_ops(block)]

    def get_flag(semaphore):
        return ir.Operation.create("emitc.subscript", results=[lvalue], operands=[flags, semaphore]).results[0]

    def assign(flag, value):
        ir.Operation.create("emitc.assign", results=[], operands=[
            flag, arith.ConstantOp(i1, ir.IntegerAttr.get(i1, value)).result])

    with ir.InsertionPoint.at_block_begin(block), ir.Location.unknown():
        flags = ir.Operation.create("emitc.variable", results=[
            ir.Type.parse(f"!emitc.array<{max(semaphores) + 1}xi1>", ctx)], attributes={
                "value": ir.Attribute.parse('#emitc.opaque<"{}">', ctx)}).results[0]
    for op in ops:
        if op.name == ts.DMA and attr_int(op, ts.ATTR_DIR) == ts.DIR_LOAD:
            if _get_slots(op.operands[1]) & semaphores:
                with ir.InsertionPoint(op), ir.Location.unknown():
                    assign(get_flag(op.operands[1]), 1)
        elif op.name == ts.MEMORY_BAR and _get_slots(op.operands[0]) & semaphores:
            with ir.InsertionPoint(op), ir.Location.unknown():
                flag = get_flag(op.operands[0])
                ran = ir.Operation.create("emitc.load", results=[i1], operands=[flag]).results[0]
            with ir.InsertionPoint(_guard_with_if(op, ran).then_block.operations[0]), ir.Location.unknown():
                assign(flag, 0)


def run(module, state, **_):
    semaphores = _guard_live_sizes(state.block)
    _find_unloaded(state.block, frozenset(), semaphores)
    if semaphores:
        _guard_barriers(state.block, semaphores)
