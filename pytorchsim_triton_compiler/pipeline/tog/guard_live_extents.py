"""togsim-guard-live-extents: a sized DMA runs under `if` its sizes are positive, and a barrier that may stand where no load on its
semaphore ran since the one before says so (togsim.ATTR_IF_LOADED): the TOG waits there only if one did."""
from ...support.ir_utils import const_int
from ...dialect import togsim as ts
from ...support.ir_utils import BRANCH_OPS, attr_i64_array, attr_int, walk_ops
from .tog_builder import ir


def run(module, state, **_):
    _guard_live_sizes(state.block)
    _mark_barriers(state.block, frozenset(), True)


def _guard_live_sizes(block):
    from mlir.dialects import arith, scf
    idx = ir.IndexType.get()
    for op in [o.operation for o in walk_ops(block)]:
        if op.name == ts.DMA and ts.ATTR_DYN_DIMS in op.attributes:
            dyn = list(op.operands)[2:2 + len(attr_i64_array(op, ts.ATTR_DYN_DIMS))]
            if all((const_int(e) or 0) > 0 for e in dyn):
                continue
            with ir.InsertionPoint(op), ir.Location.unknown():
                zero = arith.ConstantOp(idx, ir.IntegerAttr.get(idx, 0)).result
                cond = None
                for e in dyn:
                    c = arith.CmpIOp(arith.CmpIPredicate.sgt, e, zero).result
                    cond = c if cond is None else arith.AndIOp(cond, c).result
                guard = scf.IfOp(cond)
            with ir.InsertionPoint(guard.then_block), ir.Location.unknown():
                scf.YieldOp([])
            op.move_before(list(guard.then_block.operations)[0])


def _mark_barriers(block, loaded, mark):
    """The semaphores a load has surely signalled since their last barrier, after `block`, entered with `loaded`; `mark`: the
    barriers on others are marked."""
    for op in [o.operation for o in block.operations]:
        if op.name == ts.DMA and attr_int(op, ts.ATTR_DIR) == ts.DIR_LOAD:
            loaded |= {const_int(op.operands[1])}
        elif op.name == ts.MEMORY_BAR:
            semaphore = const_int(op.operands[0])
            if mark and semaphore not in loaded:
                op.attributes[ts.ATTR_IF_LOADED] = ir.UnitAttr.get(op.context)
            loaded -= {semaphore}
        elif op.regions and op.name in BRANCH_OPS:
            arms = [_mark_barriers(b, loaded, mark) for r in op.regions for b in r.blocks]
            if any(not list(r.blocks) for r in op.regions):
                arms.append(loaded)
            loaded = frozenset.intersection(*arms)
        elif op.regions:
            bodies = [b for r in op.regions for b in r.blocks]
            while True:
                after = frozenset.intersection(loaded, *[_mark_barriers(b, loaded, False) for b in bodies])
                if after == loaded:
                    break
                loaded = after
            if mark:
                for b in bodies:
                    _mark_barriers(b, loaded, True)
    return loaded
