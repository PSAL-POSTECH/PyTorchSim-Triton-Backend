"""togsim-verify-reads: the TOG reads a buffer a load fills only after a wait on that load's semaphore on every path,
and no op reads a buffer nothing fills; TOGSim is told no buffer, so the compiler judges this from the read
and written buffers each togsim op states, before a DMA or a barrier is guarded."""
from ...dialect import togsim as ts
from ...dialect.pytorchsim import ops_named
from ...contract.scratchpad import scalar_symbol
from ...support.carried_buffers import FOR_LOOPS, get_carried, get_inits, get_yielded
from ...support.ir_utils import attr_i64_array, attr_int, const_int, trip_count
from ...support.scratchpad_arguments import argument_slots, scalar_copies

_BRANCHES = ("scf.if", "affine.if", "scf.index_switch")


class _Call:
    """One togsim op: the buffers it reads, those it fills, and for a load the slot it signals and what it fills."""

    def __init__(self, text, reads, fills, slot=None, loads=()):
        self.text, self.reads, self.fills, self.slot, self.loads = text, reads, fills, slot, loads


class _Wait:
    def __init__(self, slot):
        self.slot = slot


class _Branch:
    """Arms of which one runs, or none of them when `may_skip`."""

    def __init__(self, arms, may_skip):
        self.arms, self.may_skip = arms, may_skip


class _Loop:
    """Bodies run any number of times: in any order, or in turn each trip and the first at least once when `in_turn`
    (scf.while, or a loop of constant bounds that makes a trip). `carried`: the (init, iter_arg, yielded, result) of
    each semaphore and of each buffer it hands on."""

    def __init__(self, bodies, in_turn, carried=((), ())):
        self.bodies, self.in_turn, self.carried = bodies, in_turn, carried

    def rename(self, pending, old, new):
        """`pending` with what the loop names as the `old` of a carried one named as its `new`."""
        slots, buffers = ({c[old]: c[new] for c in of} for of in self.carried)
        return frozenset((slots.get(s, s), buffers.get(b, b)) for s, b in pending)


_INIT, _ARG, _YIELDED, _RESULT = range(4)


def run(module, state, **_):
    """Refuse the TOG of `state.block` when an op may read a buffer before the wait on the load filling it, or reads
    one that no load or compute fills and is no scratchpad argument's slot or scalar copy."""
    flow = _read_block(state.block, _get_semaphores(state.block))
    labels, slots = state.bufs.labels(), {*argument_slots(module), *map(scalar_symbol, scalar_copies(module))}
    _refuse_never_filled(flow, {b for b, label in enumerate(labels) if label in slots}, labels)
    _run(flow, frozenset(), labels)


def _slot(semaphore):
    """A semaphore operand's slot: its constant, as emit_cpp takes it, else the value itself."""
    c = const_int(semaphore)
    return semaphore if c is None else c


def _get_semaphores(block):
    """Each value a DMA or a barrier of `block` names as its semaphore, and each the for loops hand on to one."""
    seen, todo = set(), [o.operands[0 if o.name == ts.MEMORY_BAR else 1]
                         for o in ops_named(block.owner, ts.MEMORY_BAR, ts.DMA)]
    while todo:
        v = todo.pop()
        if v not in seen:
            seen.add(v)
            todo += (get_carried(v) or ())[1:]
    return seen


def _ids(op, key):
    """The buffers `op` names under `key`; an id below 0 names none (BufferIds.of)."""
    return [b for b in attr_i64_array(op, key, []) if b >= 0]


def _never_runs(dma):
    """Whether `dma` states a run-time sized dim of constant 0 or less (a fill chunk's): it never runs."""
    n = len(attr_i64_array(dma, ts.ATTR_DYN_DIMS, []))
    return any(e is not None and e <= 0 for e in map(const_int, list(dma.operands)[2:2 + n]))


def _read_block(block, semaphores):
    """`block` as a list of _Call, _Wait, _Branch and _Loop, in program order; `semaphores` of _get_semaphores."""
    out = []
    for op in [o.operation for o in block.operations]:
        regions = [[_read_block(b, semaphores) for b in r.blocks] for r in op.regions]
        if op.name == ts.MEMORY_BAR:
            out.append(_Wait(_slot(op.operands[0])))
        elif op.name in (ts.DMA, ts.COMPUTE):
            text = str(op).splitlines()[0][:160]
            reads, writes = _ids(op, ts.ATTR_READ_BUFS), _ids(op, ts.ATTR_WRITE_BUFS)
            if op.name == ts.COMPUTE:
                out.append(_Call(text, reads, writes))
            elif _never_runs(op):
                out.append(_Call(text, [], writes))
            elif attr_int(op, ts.ATTR_DIR) == ts.DIR_LOAD:
                out.append(_Call(text, reads, writes, _slot(op.operands[1]), writes))
            else:
                out.append(_Call(text, reads, []))
        elif not regions:
            continue
        elif op.name in _BRANCHES:
            arms = [_region(blocks) for blocks in regions if blocks]
            out.append(_Branch(arms, len(arms) < len(regions)))
        else:
            out.append(_Loop([_region(blocks) for blocks in regions], op.name == "scf.while" or bool(trip_count(op)),
                             _get_handed_on(op, semaphores)))
    return out


def _get_handed_on(op, semaphores):
    """_Loop's `carried` of a for loop: the iter_args among `semaphores` (a counter may start at one's constant), and
    the buffers it states (ts.ATTR_CARRIED_BUFS)."""
    if op.name not in FOR_LOOPS:
        return (), ()
    args = list(op.regions[0].blocks[0].arguments)[1:]
    slots = [tuple(map(_slot, of)) for of in zip(get_inits(op), args, get_yielded(op), op.results)
             if of[_ARG] in semaphores or of[_RESULT] in semaphores]
    ids = attr_i64_array(op, ts.ATTR_CARRIED_BUFS, [])
    return slots, [tuple(ids[i:i + 4]) for i in range(0, len(ids), 4)]


def _region(blocks):
    """A region's flow: its one block, or blocks branched between in an order this pass does not follow."""
    return blocks[0] if len(blocks) == 1 else [_Loop(blocks, False)]


def _calls(flow):
    for step in flow:
        if isinstance(step, _Call):
            yield step
        for inner in getattr(step, "arms", None) or getattr(step, "bodies", ()):
            yield from _calls(inner)


def _loops(flow):
    for step in flow:
        if isinstance(step, _Loop):
            yield step
        for inner in getattr(step, "arms", None) or getattr(step, "bodies", ()):
            yield from _loops(inner)


def _refuse_never_filled(flow, filled, labels):
    for call in _calls(flow):
        filled.update(call.fills)
    carried = [set(buffer) for loop in _loops(flow) for buffer in loop.carried[1]]
    while any(filled & names and not names <= filled for names in carried):
        filled.update(*[names for names in carried if filled & names])
    for call in _calls(flow):
        for b in call.reads:
            if b not in filled:
                raise RuntimeError(f"the TOG reads buffer {labels[b]}, which no load or compute of the kernel "
                                   f"fills and no argument is: {call.text}")


def _run(flow, pending, labels):
    """The (slot, buffer) pairs of loads that may not be waited yet after `flow`, entered with `pending`; refuses a
    read of such a buffer."""
    for step in flow:
        if isinstance(step, _Wait):
            pending = frozenset(p for p in pending if p[0] != step.slot)
        elif isinstance(step, _Call):
            for slot, b in sorted(pending, key=str):
                if b in step.reads:
                    raise RuntimeError(
                        f"the TOG reads buffer {labels[b]} before the wait on semaphore {slot}, which a load "
                        f"filling it signals: on some path no wait on it stands between that load and {step.text}")
            pending = pending | {(step.slot, b) for b in step.loads}
        elif isinstance(step, _Branch):
            after = [_run(arm, pending, labels) for arm in step.arms]
            pending = frozenset().union(*after, pending if step.may_skip else ())
        else:
            pending = _run_loop(step, pending, labels)
    return pending


def _run_loop(loop, pending, labels):
    """`pending` grown to what any number of trips leave, each body judged from there; what the loop hands on is named
    as each trip has it."""
    before, pending = pending, loop.rename(pending, _INIT, _ARG)
    while True:
        if loop.in_turn:
            leaves = after = _run(loop.bodies[0], pending, labels)
            for body in loop.bodies[1:]:
                after = _run(body, after, labels)
            grown = pending | loop.rename(after, _YIELDED, _ARG)
        else:
            leaves = frozenset().union(*[_run(body, pending, labels) for body in loop.bodies])
            grown = pending | loop.rename(leaves, _YIELDED, _ARG)
        if grown == pending:
            left = loop.rename(leaves, _YIELDED, _RESULT)
            return left if loop.in_turn else left | loop.rename(before, _INIT, _RESULT)
        pending = grown
