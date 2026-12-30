"""togsim-place-barriers: a wait stands as late as what it waits for allows, and the program is then cut into tiles there.
The scheduler orders a block by the waits place_waits put in it, ahead of the first op of the block that needs the
transfer; here the order is settled, and a wait goes on past the end of its block, into a branch or a loop. From where the
code waits, a wait for loads moves down every path until work touches the buffer they fill (reads it, computes into it,
loads it again), or until no path reads what they brought before it is filled anew, the end of the block that allocates the
buffer at the latest: the buffer's place may be another's from there on (its life is over, scratchpad_lives), and a load
still under way would land in it. So the transfers a loop or a branch begins with start ahead of a wait for loads before
it, and a load made for the next trip is waited for in that trip. The work between two ops that cut (cuts) is one piece: a
wait stands before it or after it. A wait may so stand where no load ran since the last one (guard_live_extents guards it).
A wait only stores or fill chunks signal is none of the TOG's: it is marked (NOT_STATED) and cuts nothing."""
from ...dialect.pytorchsim import RECORD_TRANSFER, RECORD_WAIT, is_load, ops_named
from ...support.carried_buffers import get_carried, get_reaching_values
from ...support.descriptor import is_pad_chunk
from ...support.ir_utils import BRANCH_OPS, const_int, op_of
from . import dependence_analysis as dep
from .tog_builder import NOT_STATED, _find_kernel, cuts, holds_no_work, ir


class _Step:
    """A piece of a block, `op` its first op: a load on one of the semaphores `slots`, a wait on one of them, an op with
    `bodies`, else work or a store. `reads` and `writes`: the buffers it touches, or may, where a loop hands them on."""

    def __init__(self, op, kind="work", slots=frozenset(), bodies=()):
        self.op, self.kind, self.slots, self.bodies = op, kind, slots, bodies
        self.operations, self.reads, self.writes = [], frozenset(), frozenset()


def run(module, state, **_):
    """The waits on a semaphore a loop hands on, or whose loads fill what is no buffer, stay where they are."""
    func = _find_kernel(module)
    for op in _find_dropped(ops_named(func, RECORD_TRANSFER), ops_named(func, RECORD_WAIT)):
        op.attributes[NOT_STATED] = ir.UnitAttr.get(op.context)
    steps = _read_block(func.regions[0].blocks[0], func)
    fills = {}
    for step in _walk(steps):
        if step.kind == "load":
            for slot in step.slots:
                fills[slot] = fills.get(slot, frozenset()) | step.writes
    fills = {slot: found for slot, found in fills.items() if None not in found}
    moved = [s.op for s in _walk(steps) if s.kind == "wait" and len(s.slots) == 1 and s.slots <= fills.keys()]
    live = {}
    _find_live(steps, frozenset(), live)
    _sink(steps, frozenset(), fills, live, True)
    for op in moved:
        op.erase()


def _find_dropped(transfers, waits):
    """The waits no load the TOG moves signals: every transfer on their semaphore is a store, or a fill chunk."""
    signals, dropped = {}, []
    for op in transfers:
        signals.setdefault(op.opview.semaphore, []).append(op)
    for op in waits:
        on = signals.get(op.opview.semaphore, [])
        loads = [is_load(o) for o in on]
        if const_int(op.opview.amount) is None:
            raise RuntimeError(f"a wait whose amount is not a constant cannot be stated in a TOG: {op}")
        if on and (not any(loads) or all(is_pad_chunk(o) for o in on)):
            dropped.append(op)
        elif not all(loads):
            raise RuntimeError(f"a wait's semaphore is signalled by a load and a store at once: {op}")
    return dropped


def _get_slots(semaphore):
    """The numbers of the semaphores `semaphore` may be."""
    return frozenset(const_int(v) for v in get_reaching_values(semaphore))


def _get_buffers(found):
    """The buffers `found` (dependence_analysis') may be: those a loop hands on in turn are each of what it starts from."""
    out = set()
    for b in found:
        if b is None or isinstance(b, str) or get_carried(b) is None:
            out.add(b)
        else:
            out.update(dep.buffer_of(v) for v in get_reaching_values(b))
    return frozenset(out)


def _read_block(block, func):
    """`block` as steps, in program order."""
    steps, work = [], None
    for op in [o.operation for o in block.operations]:
        if not cuts(op, func):
            if work is None:
                work = _Step(op)
                steps.append(work)
            if not holds_no_work(op):
                work.operations.append(op)
            continue
        work = None
        if op.name == RECORD_WAIT:
            steps.append(_Step(op, "wait", _get_slots(op.opview.semaphore)))
        elif op.name == RECORD_TRANSFER:
            tx, at = op.opview, len(steps)
            steps.append(_Step(op))
            into = _get_buffers([dep.buffer_of(tx.sram)])
            index = _get_buffers([] if tx.gather_indices is None else [dep.buffer_of(tx.gather_indices)])
            if is_load(op):
                steps[at].kind, steps[at].slots = "load", _get_slots(tx.semaphore)
                steps[at].reads, steps[at].writes = index, into
            else:
                steps[at].reads = index | into
        else:
            steps.append(_Step(op, "control", bodies=[_read_block(b, func) for r in op.regions for b in r.blocks]))
    for step in steps:
        if step.operations:
            step.reads, step.writes = map(_get_buffers, dep.compute_buffers(step))
    return steps


def _walk(steps):
    for step in steps:
        yield step
        for body in step.bodies:
            yield from _walk(body)


def _may_skip(op):
    """Whether control may pass `op`, which has regions, by none of them."""
    return op.name not in BRANCH_OPS or any(not list(r.blocks) for r in op.regions)


def _find_live(steps, after, live):
    """The buffers some path from the start of `steps` reads, or computes into, before a load fills them anew, `after` those at
    their end; `live`: the same by step, right behind it, and by the first under (step, "start"), at their start. What their
    block allocates is not there before it."""
    now = after
    for step in reversed(steps):
        live[step] = now
        if step.kind == "load":
            now = (now - step.writes if len(step.writes) == 1 else now) | step.reads
        elif step.kind == "work":
            now |= step.reads | step.writes
        elif step.kind == "control":
            into = now if _may_skip(step.op) else frozenset()
            if step.op.name in BRANCH_OPS:
                now = into.union(*[_find_live(b, now, live) for b in step.bodies])
                continue
            while True:
                grown = into.union(*[_find_live(b, into, live) for b in step.bodies])
                if grown == into:
                    break
                into = grown
            now = into
    if steps:
        now = live[steps[0], "start"] = frozenset(
            b for b in now if isinstance(b, str) or op_of(b.owner).block != steps[0].op.block)
    return now


def _sink(steps, due, fills, live, place):
    """The semaphores whose wait is still to come after `steps`, entered with `due`; `place`: the waits are put."""
    def wait(slots, at):
        if place:
            for slot in sorted(slots):
                _build_wait(at.op, slot)
        return due - slots

    if steps:
        due = wait(_find_over(due, fills, live[steps[0], "start"]), steps[0])
    for step, behind in zip(steps, steps[1:] + [None]):
        if step.kind == "wait":
            due |= step.slots & fills.keys() if len(step.slots) == 1 else frozenset()
        elif step.kind != "control":
            touched = step.reads | step.writes
            due = wait(frozenset(slot for slot in due if fills[slot] & touched), step)
        elif step.op.name in BRANCH_OPS:
            arms = [_sink(b, due, fills, live, place) for b in step.bodies]
            due = frozenset().union(*arms, due if _may_skip(step.op) else ())
        else:
            while True:
                grown = due.union(*[_sink(b, due, fills, live, False) for b in step.bodies])
                if grown == due:
                    break
                due = grown
            if place:
                for b in step.bodies:
                    _sink(b, due, fills, live, True)
        if behind is not None:
            due = wait(_find_over(due, fills, live[step]), behind)
    return due


def _find_over(due, fills, live):
    """Those of `due` that filled a buffer whose bytes no path reads any more."""
    return frozenset(slot for slot in due if not fills[slot] <= live)


def _build_wait(op, slot):
    """A wait before `op` for all the loads on `slot` (the TOG's barrier takes every byte its semaphore counts)."""
    index = ir.IndexType.get(op.context)
    with ir.InsertionPoint(op), ir.Location.unknown(op.context):
        semaphore, amount = [ir.Operation.create("arith.constant", results=[index],
                                                 attributes={"value": ir.IntegerAttr.get(index, n)}).results[0] for n in (slot, 1)]
        ir.Operation.create(RECORD_WAIT, results=[], operands=[semaphore, amount])
