"""togsim-erase-data-ops: the TOG is the kernel's control flow, its calls and what these are computed from; every other
op with a memory effect is erased. What such an op gave and something still reads is a togsim.data_value from here on,
which togsim-eliminate-dead-code drops or refuses. Refuses a loop that holds a call and is no node of the TOG."""
from ...dialect import togsim as ts
from ...dialect.pytorchsim import branch_controls, is_loop, is_memory_effect_free, ops_named
from ...support.carried_buffers import FOR_LOOPS, get_inits, get_yielded
from ...support.ir_utils import i64_array, str_attr, walk_ops
from .tog_builder import ir


def run(module, state, **_):
    _state_carried_buffers(state.block, state.bufs)
    _erase_data_ops(state.block)
    _refuse_loops_without_a_node(state.block, state.builder)


def _state_carried_buffers(block, bufs):
    """Each for loop that hands scratchpad buffers on in turn, whose memref iter_args go, states their ids
    (ts.ATTR_CARRIED_BUFS), [init, iter_arg, yielded, result] of each. Only attributes are set, so buffer_of's
    `permuted` holds from loop to loop."""
    from ...support.bank_layout import in_scratchpad
    from .dependence_analysis import buffer_of
    permuted = {}
    for loop in ops_named(block.owner, *FOR_LOOPS):
        args = list(loop.regions[0].blocks[0].arguments)[1:]
        ids = [bufs.of(buffer_of(v, permuted))
               for values in zip(get_inits(loop), args, get_yielded(loop), loop.results)
               if in_scratchpad(values[1].type) and buffer_of(values[1], permuted) == values[1] for v in values]
        if ids:
            loop.attributes[ts.ATTR_CARRIED_BUFS] = i64_array(ids)


def _erase_data_ops(block):
    """Erases the ops of `block`, and of the loops and branches in it, that have an effect and are no call. The last
    goes first, and with it the ops without an effect that it alone read, so few values are left to stand for."""
    for op in [o.operation for o in reversed(list(block.operations))]:
        if op.name in ts.OP_NAMES or op.name == ts.ATTRIBUTE:
            continue
        if len(op.regions):
            if is_loop(op) or branch_controls(op) is not None:
                for inner in [b for region in op.regions for b in region.blocks]:
                    _erase_data_ops(inner)
                continue
            if _holds_a_call(op):
                raise RuntimeError(f"{op.name} holds a call of the TOG and states no control flow, so when the call "
                                   f"runs is not known")
        read = [r for r in op.results if any(True for _ in r.uses)]
        if is_memory_effect_free(op):
            if len(op.results) and not read:
                op.erase()
            continue
        for r in read:
            r.replace_all_uses_with(ir.Operation.create(
                ts.DATA_VALUE, results=[r.type], attributes={"maker": str_attr(op.name)}, loc=op.location,
                ip=ir.InsertionPoint(op)).results[0])
        op.erase()


def _refuse_loops_without_a_node(block, builder):
    """gem5 measures every trip of a loop that holds a call and has no node, and TOGSim simulates them too."""
    nodes = {n.op.operation for n in builder.loop_nodes}
    left = [o.operation.name for o in walk_ops(block)
            if is_loop(o) and o.operation not in nodes and _holds_a_call(o.operation)]
    if left:
        raise RuntimeError(f"{len(left)} loop(s) survive into the TOG without a node, so gem5 measures every trip of "
                           f"them and TOGSim simulates them too: {left}")


def _holds_a_call(op):
    return bool(ops_named(op, *ts.OP_NAMES))
