"""togsim-guard-live-extents: a sized DMA runs under `if` its sizes are positive, a barrier under `if` one of
its loads ran; the DMAs so guarded are stamped on the kernel for tile_types.json (skippable_dmas)."""
import json

from ...support.descriptor import block_within
from ...support.ir_utils import const_int
from ...dialect import togsim as ts
from ...support.ir_utils import attr_i64_array, attr_int, str_attr, walk_ops
from .tog_builder import _find_kernel, ir


def _guard_live_sizes(block):
    """A sized DMA runs under `if` its sizes are positive, a barrier under `if` one of its loads ran;
    returns [dir, arg, dims, strides, written buffers] of each DMA so guarded (a skipped load's buffers hold
    its masked fill)."""
    from mlir.dialects import arith, scf
    idx = ir.IndexType.get()
    guards = {}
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
            guards[op] = cond
    for b in dict.fromkeys(o.operation.block for o in walk_ops(block)):
        _guard_barriers(b, guards)
    return [[attr_int(op, ts.ATTR_DIR), attr_int(op, ts.ATTR_ARG_ID), attr_i64_array(op, ts.ATTR_DIMS),
             attr_i64_array(op, ts.ATTR_STRIDES), attr_i64_array(op, ts.ATTR_WRITE_BUFS, [])] for op in guards]


def _nested_ops(op):
    """Every op inside `op`'s regions, at any depth."""
    for region in op.regions:
        for b in region.blocks:
            for o in b.operations:
                yield o.operation
                yield from _nested_ops(o.operation)


def _hoisted(value, anchor):
    """`value` as an operand `anchor` may take: itself where its block encloses `anchor`'s, else a copy of the
    arith ops it comes from, made before `anchor` (a loop's own values are never copied: descriptor.py sizes
    an async load waited elsewhere only by bounds defined outside the loop)."""
    owner = value.owner
    if isinstance(owner, ir.Block) or not owner.operation.name.startswith("arith."):
        if block_within(anchor.block, owner if isinstance(owner, ir.Block) else owner.operation.block):
            return value
        raise RuntimeError(f"a barrier's guard needs {value}, which sits inside the loop its loads run in")
    if block_within(anchor.block, owner.operation.block):
        return value
    operands = [_hoisted(v, anchor) for v in owner.operation.operands]
    with ir.InsertionPoint(anchor):
        clone = owner.operation.clone()
    for i, v in enumerate(operands):
        clone.operands[i] = v
    return clone.results[0]


def _guard_barriers(block, guards):
    """Each barrier of `block` whose async loads since the last on its semaphore all run under an
    `if`, under the disjunction of theirs."""
    from mlir.dialects import arith, scf
    pending = []

    def take(semaphore):
        got = [c for s, c in pending if s == semaphore]
        pending[:] = [(s, c) for s, c in pending if s != semaphore]
        return got

    for op in [o.operation for o in block.operations]:
        dma = op
        if op.name == "scf.if" and len(op.regions[0].blocks[0].operations) == 2:
            dma = list(op.regions[0].blocks[0].operations)[0].operation
        if (dma.name == ts.DMA and attr_int(dma, ts.ATTR_DIR) == ts.DIR_LOAD
                and ir.BoolAttr(dma.attributes[ts.ATTR_IS_ASYNC]).value):
            pending.append((dma.operands[1], guards.get(dma)))
        elif op.name in ("scf.for", "affine.for", "scf.if", "scf.while"):
            for inner in _nested_ops(op):
                if (inner.name == ts.DMA and attr_int(inner, ts.ATTR_DIR) == ts.DIR_LOAD
                        and ir.BoolAttr(inner.attributes[ts.ATTR_IS_ASYNC]).value):
                    pending.append((inner.operands[1], guards.get(inner)))
        elif op.name == ts.MEMORY_BAR:
            conds = take(op.operands[0])
            if conds and all(c is not None for c in conds):
                with ir.InsertionPoint(op), ir.Location.unknown():
                    cond = None
                    for c in conds:
                        c = _hoisted(c, op)
                        cond = c if cond is None else arith.OrIOp(cond, c).result
                    guard = scf.IfOp(cond)
                with ir.InsertionPoint(guard.then_block), ir.Location.unknown():
                    scf.YieldOp([])
                op.move_before(list(guard.then_block.operations)[0])


def run(module, state, **_):
    skippable = _guard_live_sizes(state.block)
    if skippable:
        _find_kernel(module).operation.attributes[ts.ATTR_SKIPPABLE] = str_attr(json.dumps(skippable))
