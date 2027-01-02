"""scratchpad_lives: how long a scratchpad buffer lives, and which may lie in one place. The block that holds a buffer's
memref.alloc is its scope: each run of that block has it anew."""
from ..dialect.pytorchsim import ops_that
from .bank_layout import in_scratchpad
from .carried_buffers import FOR_LOOPS
from .ir_utils import get_op_in_block, get_uses_through_views, op_of, walk


def get_life(buffer):
    """The first and the last op of the block that allocates the scratchpad buffer `buffer` that touch it, through any
    view of it, or hold an op that does (Block::findAncestorOpInBlock); None for one nothing touches. A for loop that
    carries it, its results unread, is where it is touched."""
    from mlir.ir import IsTerminatorTrait
    block, first, last = op_of(buffer.owner).block, None, None
    for use in get_uses_through_views(buffer):
        op = op_of(use.owner)
        carries = op.name in FOR_LOOPS and not any(list(r.uses) for r in op.results if in_scratchpad(r.type))
        if op.has_trait(IsTerminatorTrait) or not carries and any(in_scratchpad(r.type) for r in op.results):
            raise ValueError(f"which scratchpad buffer is behind what {op.name} hands on is not stated: {op}")
        op = get_op_in_block(op, block)
        first = op if first is None or op.is_before_in_block(first) else first
        last = op if last is None or last.is_before_in_block(op) else last
    return None if first is None else (first, last)


def get_slots(top, lives_of=None):
    """The scratchpad buffers allocated under `top`, a list for each slot: buffers of one type, each dead before the
    next is first touched. One nothing touches is in any slot of its type. Of buffers with one life the last
    allocated comes first. `lives_of`: {buffer: [(first op, last op)]} of buffers to count with those lives instead."""
    at = {op: k for k, op in enumerate(walk(top))}
    lives, untouched, ends = [], [], {}       # ends: an op -> the place of the last op it holds
    for buffer in [r for op in reversed(ops_that(top, "BOUNDS_SCRATCHPAD")) for r in op.results]:
        own = (lives_of or {}).get(buffer)
        for life in [get_life(buffer)] if own is None else own:
            if life is None:
                untouched.append(buffer)
                continue
            first, last = life
            if last not in ends:
                ends[last] = at[last] + (len(walk(last)) if len(last.regions) else 0)
            lives.append((at[first], ends[last], buffer))
    slots = {}      # type -> [the end of the last life in it, its buffers] of each slot
    for first, last, buffer in sorted(lives, key=lambda life: life[:2]):
        of_type = slots.setdefault(buffer.type, [])
        slot = next((s for s in of_type if s[0] < first), None)
        if slot is None:
            of_type.append([last, [buffer]])
        else:
            slot[0] = last
            slot[1].append(buffer)
    for buffer in untouched:
        of_type = slots.setdefault(buffer.type, [])
        if not of_type:
            of_type.append([-1, []])
        of_type[0][1].append(buffer)
    return [buffers for of_type in slots.values() for _, buffers in of_type]
