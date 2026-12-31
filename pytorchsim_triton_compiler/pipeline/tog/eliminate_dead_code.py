"""togsim-eliminate-dead-code: the original transfers, with the DMA each holds, and waits erased, then everything the
TOG does not run: dead ops, loop iter_args and branch results nothing reads; refuses a memory read left and a loop
the TOG has no node of."""
from ...dialect.pytorchsim import branch_controls, native, terminator_controls
from ...dialect import togsim as ts
from ...support.carried_buffers import FOR_LOOPS, get_inits, get_yielded
from ...support.ir_utils import i64_array, walk_ops
from .tog_builder import _LOOP_OPS, ir


_KEEP = {
    "affine.for", "scf.for", "scf.while", "scf.if",
    "affine.yield", "scf.yield", "scf.condition", "func.return",
    ts.DMA, ts.COMPUTE, ts.MEMORY_BAR, ts.ATTRIBUTE,
}


def _results_unused(op):
    for r in op.operation.results:
        if len(list(r.uses)) > 0:
            return False
    return True


def _drop_loop_iter_args(block, builder=None):
    """Drop every loop iter_arg the TOG does not run by -- its result unread and nothing of it reaching
    a TOG op -- reading its init instead; whether any was dropped."""
    changed = False
    while True:
        tgt = keep = None
        for op in walk_ops(block):
            o = op.operation
            if o.name not in ("affine.for", "scf.for") or not len(o.results):
                continue
            args = list(o.regions[0].blocks[0].arguments)[1:]
            want = [k for k, (a, r) in enumerate(zip(args, o.results))
                    if list(r.uses) or _feeds_tog(a, [])]
            if len(want) < len(args):
                tgt, keep = op, want
                break
        if tgt is None:
            return changed
        owner = None
        if builder is not None:
            for node in builder.loop_nodes:
                if node.op.operation == tgt.operation:
                    owner = node
                    break
        fresh = _rebuild_loop(tgt, keep)
        changed = True
        if owner is not None and fresh is not None:
            owner.op = fresh


def _feeds_tog(v, seen):
    """Whether `v` reaches, through any chain of uses, an op the TOG states, a loop's bounds or a
    branch's condition: what a loop's iter_arg must keep being for the TOG to recompute it."""
    if any(x == v for x in seen):
        return False
    seen.append(v)
    for use in v.uses:
        o = use.owner.operation if hasattr(use.owner, "operation") else use.owner
        if o.name in ts.OP_NAMES or o.name == ts.ATTRIBUTE or o.name == "scf.if":
            return True
        if o.name in ("affine.for", "scf.for"):
            n_bounds = len(o.operands) - len(o.results)
            if use.operand_number < n_bounds:
                return True
            k = use.operand_number - n_bounds
            nxt = [o.regions[0].blocks[0].arguments[k + 1], o.results[k]]
        elif o.name in ("affine.yield", "scf.yield"):
            p = o.parent.operation
            k = use.operand_number
            nxt = [p.results[k]] if k < len(p.results) else []
            if p.name in ("affine.for", "scf.for"):
                nxt.append(p.regions[0].blocks[0].arguments[k + 1])
        else:
            nxt = list(o.results)
        if any(_feeds_tog(x, seen) for x in nxt):
            return True
    return False


def _rebuild_loop(op, keep):
    """`op` rebuilt with the iter_args numbered `keep` alone; the others read their inits."""
    o = op.operation
    nres = len(o.results)
    n_in = len(o.operands)
    inits = [o.operands[n_in - nres + i] for i in range(nres)]
    keep_operands = [o.operands[i] for i in range(n_in - nres)] + [inits[k] for k in keep]
    old_block = o.regions[0].blocks[0]
    oargs = list(old_block.arguments)

    attrs = {o.attributes[i].name: o.attributes[i].attr
             for i in range(len(o.attributes))}
    if "operandSegmentSizes" in attrs:
        seg = list(ir.DenseI32ArrayAttr(attrs["operandSegmentSizes"]))
        seg[-1] = len(keep)
        attrs["operandSegmentSizes"] = ir.DenseI32ArrayAttr.get(seg)

    loc = ir.Location.unknown(o.context)
    with loc:
        new = ir.Operation.create(o.name, results=[o.results[k].type for k in keep],
                                  operands=keep_operands, attributes=attrs, regions=1, loc=loc,
                                  ip=ir.InsertionPoint(o))
        nb = new.regions[0].blocks.append(oargs[0].type, *[oargs[k + 1].type for k in keep])

        oargs[0].replace_all_uses_with(nb.arguments[0])
        old_term = list(old_block.operations)[-1].operation
        for k, (ba, ini) in enumerate(zip(oargs[1:], inits)):
            if k in keep:
                ba.replace_all_uses_with(nb.arguments[1 + keep.index(k)])
                o.results[k].replace_all_uses_with(new.results[keep.index(k)])
            else:
                ba.replace_all_uses_with(ini)
                o.results[k].replace_all_uses_with(ini)

        yielded = list(old_term.operands)
        term_name = "affine.yield" if o.name == "affine.for" else "scf.yield"
        with ir.InsertionPoint(nb):
            ir.Operation.create(term_name, results=[], operands=[yielded[k] for k in keep], loc=loc)
        new_term = list(nb.operations)[0]
        for bop in list(old_block.operations)[:-1]:
            bop.operation.move_before(new_term)
        o.erase()
    return new


def _drop_branch_results(block):
    """Every branch whose results nothing reads rebuilt with none, its terminators forwarding nothing:
    the TOG takes a branch for the arm it picks, not for what the arm yields; whether any was."""
    victims = [op.operation for op in walk_ops(block) if branch_controls(op.operation) is not None
               and len(op.operation.results) and _results_unused(op)]
    for o in victims:
        attrs = {o.attributes[i].name: o.attributes[i].attr for i in range(len(o.attributes))}
        new = ir.Operation.create(o.name, results=[], operands=list(o.operands), attributes=attrs,
                                  regions=len(o.regions), loc=o.location, ip=ir.InsertionPoint(o))
        for old, fresh in zip(o.regions, new.regions):
            for b in old.blocks:
                nb = fresh.blocks.append(*[a.type for a in b.arguments])
                for a, x in zip(b.arguments, nb.arguments):
                    a.replace_all_uses_with(x)
                ops = [x.operation for x in b.operations]
                for x in ops[:-1]:
                    nb.append(x)
                with ir.InsertionPoint(nb):
                    ir.Operation.create(ops[-1].name, results=[], operands=terminator_controls(ops[-1]) or [],
                                        loc=ops[-1].location)
        o.erase()
    return bool(victims)


def _drop_empty_bodies(block):
    """Every counted loop or branch left with nothing in it and no result read erased: a compute node ran it whole."""
    empty = [op.operation for op in walk_ops(block)
             if (op.operation.name in _LOOP_OPS or branch_controls(op.operation) is not None) and _results_unused(op)
             and all(len(list(b.operations)) == 1 for r in op.operation.regions for b in r.blocks)]
    for o in empty:
        o.erase()
    return bool(empty)


def _dce(block):
    changed = True
    while changed:
        changed = False
        for op in native().ops_unread(block.owner, list(_KEEP)):
            try:
                op.erase()
                changed = True
            except Exception:
                pass


_CARRIERS = ("scf.while", "scf.for", "scf.if", "affine.for", "affine.if")


def _refuse_reads_left(block):
    """No op left reads memory: what the TOG takes from the run's data is a runtime attribute, and a
    read standing here is one the marking pass did not see. A loop or branch only carries its operands
    into regions this walk reaches."""
    from ...support.ir_utils import is_memref
    from ...dialect.pytorchsim import effects_on, ops_that
    for o in ops_that(block.owner, "TAKES_MEMREF"):
        if o.name in ts.OP_NAMES or o.name in _CARRIERS:
            continue
        if any(is_memref(v) and effects_on(o, v) & {"read", "unknown"} for v in o.operands):
            raise RuntimeError(f"a scalar DRAM read reaches the TOG unmarked: {str(o).splitlines()[0][:160]}")


def _verify_replayed_loops_are_sampled(block, builder):

    def carries_work(op):
        """Does anything in here become a call the TOG makes?"""
        for region in op.operation.regions:
            for blk in region.blocks:
                for inner in blk.operations:
                    if inner.operation.name in ts.OP_NAMES:
                        return True
                    if inner.operation.regions and carries_work(inner):
                        return True
        return False

    nodes = {n.op.operation for n in builder.loop_nodes}
    orphans = [op for op in walk_ops(block)
               if op.operation.name in _LOOP_OPS
               and op.operation not in nodes and carries_work(op)]
    if orphans:
        raise RuntimeError(
            f"{len(orphans)} loop(s) survive into the TOG without a node, "
            f"so gem5 measures every trip of them and TOGSim simulates them too: "
            f"{[op.operation.name for op in orphans]}")


def _state_carried_buffers(block, bufs):
    """Each for loop that hands scratchpad buffers on in turn, whose memref iter_args go here, states their ids
    (ts.ATTR_CARRIED_BUFS), [init, iter_arg, yielded, result] of each."""
    from ...support.bank_layout import in_scratchpad
    from .dependence_analysis import buffer_of
    for loop in [o.operation for o in walk_ops(block) if o.operation.name in FOR_LOOPS]:
        args = list(loop.regions[0].blocks[0].arguments)[1:]
        ids = [bufs.of(buffer_of(v)) for values in zip(get_inits(loop), args, get_yielded(loop), loop.results)
               if in_scratchpad(values[1].type) and buffer_of(values[1]) == values[1] for v in values]
        if ids:
            loop.attributes[ts.ATTR_CARRIED_BUFS] = i64_array(ids)


def run(module, state, **_):
    block = state.block
    _state_carried_buffers(block, state.bufs)
    for op in state.originals:
        try:
            op.operation.erase()
        except Exception:
            pass
    _dce(block)
    while _drop_loop_iter_args(block, state.builder) or _drop_branch_results(block) or _drop_empty_bodies(block):
        _dce(block)
    _refuse_reads_left(block)
    _verify_replayed_loops_are_sampled(block, state.builder)
