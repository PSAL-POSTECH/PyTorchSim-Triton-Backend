"""verify_reads -- the skeleton reads a buffer only once it is filled: a buffer a load fills is read only
after a wait on that load's semaphore, on every path (a forward may-analysis over the structured control
flow), and nothing reads a buffer that no load or compute of the kernel fills and the graph does not fill
for it (a copy node's held buffer, an argument kept on chip). Run on the kernel block before a DMA or a
barrier is guarded (build_skeleton._guard_live_extents): there a load and its barrier stand in one flow,
and every barrier is the full wait, which waits all the loads its semaphore counts.

The buffers are the roots dep_analysis.buffer_of names, as the skeleton's ops state them (read_bufs,
write_bufs, index_buf): what the compiler says an op touches, a whole buffer at a time."""
from . import togsim_ops as ts

_BRANCHES = ("scf.if", "affine.if", "scf.index_switch")


class _Call:
    """One skeleton op: the buffers it reads, those it fills, and for a load the slot it signals and the
    buffers its DMA fills by then."""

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
    """Bodies run any number of times: one after the other each trip, left after the first, when `in_turn`
    (scf.while: its condition, then its body); else in any order (a loop of one body, and an op this file
    does not know)."""

    def __init__(self, bodies, in_turn):
        self.bodies, self.in_turn = bodies, in_turn


def refuse_unfilled_reads(block, filled_outside, labels):
    """Refuse the skeleton in `block` when an op may read a buffer before the wait on the load filling it,
    or reads one nothing fills. `filled_outside`: the ids the graph fills before the kernel runs;
    `labels[id]`: the buffer's name for the message."""
    flow = _read_block(block)
    _refuse_never_filled(flow, set(filled_outside), labels)
    _run(flow, frozenset(), labels)


def _slot(sem):
    """A semaphore operand's slot: its constant, as lower_to_emitc takes it, else the value itself."""
    from ..passes.utils.ir_utils import const_int
    c = const_int(sem)
    return sem if c is None else c


def _ids(op, key):
    """The buffers `op` names under `key`; an id below 0 names none (_BufferIds.of)."""
    from ._mlir_util import attr_i64_array
    return [b for b in attr_i64_array(op, key, []) if b >= 0]


def _never_runs(dma):
    """Whether `dma` states a run-time sized dim of constant 0 or less (a fill piece's): the guard it gets
    is never true, so it signals nothing and reads nothing, and a load's buffer keeps its masked fill."""
    from ..passes.utils.ir_utils import const_int
    from ._mlir_util import attr_i64_array
    n = len(attr_i64_array(dma, ts.ATTR_DYN_DIMS, []))
    return any(e is not None and e <= 0 for e in map(const_int, list(dma.operands)[2:2 + n]))


def _read_block(block):
    """`block` as a list of _Call, _Wait, _Branch and _Loop, in program order."""
    from ._mlir_util import attr_int
    out = []
    for op in [o.operation for o in block.operations]:
        regions = [[_read_block(b) for b in r.blocks] for r in op.regions]
        if op.name == ts.MEMORY_BAR:
            out.append(_Wait(_slot(op.operands[0])))
        elif op.name in (ts.DMA, ts.COMPUTE):
            text = str(op).splitlines()[0][:160]
            reads = _ids(op, ts.ATTR_READ_BUFS)
            index = attr_int(op, ts.ATTR_INDEX_BUF, -1)
            if index >= 0 and index not in reads:
                reads.append(index)
            writes = _ids(op, ts.ATTR_WRITE_BUFS)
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
            out.append(_Loop([_region(blocks) for blocks in regions], op.name == "scf.while"))
    return out


def _region(blocks):
    """A region's flow: its one block, or blocks branched between in an order this file does not follow."""
    return blocks[0] if len(blocks) == 1 else [_Loop(blocks, False)]


def _calls(flow):
    for step in flow:
        if isinstance(step, _Call):
            yield step
        for inner in getattr(step, "arms", None) or getattr(step, "bodies", ()):
            yield from _calls(inner)


def _refuse_never_filled(flow, filled, labels):
    for call in _calls(flow):
        filled.update(call.fills)
    for call in _calls(flow):
        for b in call.reads:
            if b not in filled:
                raise RuntimeError(f"the TOG reads buffer {labels[b]}, which no load or compute of the kernel "
                                   f"fills, no copy node holds and no argument on chip keeps: {call.text}")


def _run(flow, pending, labels):
    """The (slot, buffer) pairs of loads that may not be waited yet after `flow`, entered with `pending`;
    refuses a read of such a buffer."""
    for step in flow:
        if isinstance(step, _Wait):
            pending = frozenset(p for p in pending if p[0] != step.slot)
        elif isinstance(step, _Call):
            for slot, b in sorted(pending, key=str):
                if b in step.reads:
                    raise RuntimeError(
                        f"the TOG reads buffer {labels[b]} before the wait on semaphore {slot}, which a load "
                        f"filling it signals: on some path no wait on it stands between that load and "
                        f"{step.text}")
            pending = pending | {(step.slot, b) for b in step.loads}
        elif isinstance(step, _Branch):
            after = [_run(arm, pending, labels) for arm in step.arms]
            pending = frozenset().union(*after, pending if step.may_skip else ())
        else:
            pending = _run_loop(step, pending, labels)
    return pending


def _run_loop(loop, pending, labels):
    """`pending` grown to what any number of trips leave, each body judged from there."""
    while True:
        if loop.in_turn:
            leaves = after = _run(loop.bodies[0], pending, labels)
            for body in loop.bodies[1:]:
                after = _run(body, after, labels)
            grown = pending | after
        else:
            leaves = pending
            grown = pending.union(*[_run(body, pending, labels) for body in loop.bodies])
        if grown == pending:
            return leaves
        pending = grown
