"""Building blocks for unit declarations (units/<name>.py). Not the scheduler: scheduler.py never imports this
file; a declaration may. The scheduler sees only the state-machine interface of scheduler.UNIT_FIELDS
("start", "step", "resources").

A state is a hashable value. A token ("tok") is what the scheduler names a push by when it wants to know which push a
pop's data comes from; None is a push the scheduler does not follow (outside the block it pairs, or no pairing at
all). Shares are fractions of one push's data ("part": which part of it, e.g. a resource), so a pop that takes half
of a push's registers has share 0.5 of that push.

step(op, role, state, tok, c) returns a dict (Step); unset keys take these defaults:
  state  the next state (required)
  delta  {resource: change of what the unit holds}             {}
  made   results this op completes, for a clock that has not paired pushes and pops: each is one entry of the
         unit's ready FIFO, ready `delay` cycles after the op issues                     0
  delay  cycles from issue to those results                                              0
  parts  the parts of this push's data a pop can take (keys of src shares)               []
  src    a pop: [(tok, part, share)] -- the pushes whose data it takes, and how much of each
         ([]: what it takes is out of the unit already, it waits for no push)            []
  takes  a pop: entries of the ready FIFO it waits for, for that unpaired clock          0
  limit  {resource: the most the unit may hold of it when the op issues}: an op that adds to it does not pass
         ahead of this one                                                               {}
  short  a pop: how much it asked that the state does not hold                            0
  bind   None, or what this op does with the unit's data that a different order of the unit ops could change
         (the scheduler keeps every op's bind what program order gives it)                None
  fault  None, or why the unit cannot take the op in this state (a fault, an abort, or a wait that never ends)
"""

import math

EPS = 1e-9

# The cells (scheduler.UNIT_OPTIONAL "cells") of a unit whose pushes and pops meet in its FIFOs alone (fifo): a push
# adds at the tails, a pop takes at the heads, so what either reads of the other is the data it takes, which its
# Step's `src` names, and the room, which is the budget's.
FIFO_CELLS = {"push": ("in",), "pop": ("out",)}


def stalling_line(queue, stages, sizes):
    """What a stalled pipeline holds, guaranteed, on top of the two queues around it, for a unit built as
    input queue (`queue` units) -> a line of L = `stages` stages, one unit entering a cycle -> output queue (`queue`
    units), whose head, finished, waits while the output queue is full and then stops the whole line (no unit ages
    or enters: Coprocessor include/cp/pipeline.hpp Pipeline blocked()). `sizes`: every amount the function's ops
    move of the resource, pushes and pops alike (the body's `sizes`). Returns g when L >= g, else 0, with
    g = gcd(queue, every amount); 0 when an amount is not an integer or the function moves none.

    Claim: a push P that waits forever finds at least min(g, L) units in the line, so outstanding <= queues +
    min(g, L) (P included) never waits forever. Every amount and the queues being multiples of g, only a multiple
    of g can be outstanding: what is usable of min(g, L) is g when L >= g and nothing below.
    Argument. P waits forever only at the unit's head with the input queue full and the line standing (else the
    input drains and P moves on), i.e. the line's head H finished and the output queue full; every pop before P has
    completed (the unit runs its instructions in order). Numbering the units in push order, the output queue holds
    exactly those after the popped ones, so H's number = popped + output size, a multiple of g (pops and the queue
    are multiples of g). Pushes are multiples of g, so H .. H+g-1 belong to one push, whose units were all in the
    input queue (or put there one a cycle as it drained) before H entered: they followed H on the next moving
    cycles, and when H reached age L those that entered at most L-1 moving cycles after it are in: min(g, L) with H.
    Properties of the unit's model the argument uses (what using this function asserts of the unit; recheck them
    when the model or its framework changes -- the proof of concept transcribed sfu.hpp and the framework of the
    time (ABI 13; include/cp/ at ABI 14) into a small model
    and checked the claim exhaustively on small sizes: 108 (queue, L, g) combinations, programs of length <= 6 / <= 4,
    pushes and pops of unequal sizes included, no deadlock within the bound; the smallest outstanding that can wait
    forever is queues + 2g (L >= g) or queues + g (L < g), so the bound is tight on that model):
      (a) one unit enters per moving cycle and a unit that entered k moving cycles after H is in when H finishes
          for every k <= L-1 (cp::Model::tick, src/cp.cc: each Unit::cycle(), then each Block::cycle(); the
          transcription with the aging moved first, sfu_model_ageorder.py, gives the same bound);
      (b) the unit moves its input queue into the line before its head instruction acts (Sfu::cycle: output,
          input -> line, head), so nothing else enters the line between the units of one push while that push
          waits in the input queue;
      (c) a queue slot freed in a cycle is taken until the next (Queue::available): with a queue of 1 a push's
          units enter every second cycle; then g = 1 (the gcd includes the queue) and the claim needs H alone.
    NOT covered: anything else sharing the line (a unit whose line also takes other instructions must not use this
    while those can be in it), and a machine with fewer stages or another queue size than the one compiled for
    (the scheduler reports the keys the unit's "resources" read in relies_on)."""
    if not sizes:
        return 0
    g = int(queue)
    for a in sizes:
        if a != int(a):
            return 0
        g = math.gcd(g, int(a))
    return g if int(stages) >= g else 0


def fifo(amount, results, delay):
    """A unit that is one FIFO per resource: a push adds `amount` to each resource it names, a pop takes from the
    oldest of each. amount(op, role, c) -> {res: delta}; results(op, c) -> the pops one push's data feeds as the
    lowering pops it (the unpaired clock); delay(op, c) -> cycles from a push's issue to its data's readiness.
    State: a tuple, per resource in name order, of the chunks outstanding, oldest first: (tok, amount left, amount
    the push added). Pushes the scheduler does not follow (tok None) are one chunk."""

    def start(c):
        return ()

    def step(op, role, state, tok, c):
        q = {res: list(chunks) for res, chunks in state}
        out = {"delta": {}, "src": [], "short": 0}
        amt = amount(op, role, c)
        parts = []
        for res in sorted(amt):
            d = amt[res]
            if not d:
                continue
            out["delta"][res] = d
            chunks = q.setdefault(res, [])
            if d > 0:
                parts.append(res)
                if tok is None and chunks and chunks[-1][0] is None:
                    last = chunks[-1]
                    chunks[-1] = (None, last[1] + d, None)
                else:
                    chunks.append((tok, d, d if tok is not None else None))
            else:
                need = -d
                while need > EPS and chunks:
                    t_, left, total = chunks[0]
                    part = min(need, left)
                    need -= part
                    if t_ is not None:
                        out["src"].append((t_, res, part / total))
                    else:
                        out["src"].append((None, res, 0.0))
                    if left - part <= EPS:
                        chunks.pop(0)
                    else:
                        chunks[0] = (t_, left - part, total)
                out["short"] = max(out["short"], need)
        out["state"] = tuple(sorted((res, tuple(ch)) for res, ch in q.items() if ch))
        if role == "push":
            out["parts"] = parts
            if parts:
                out["made"] = results(op, c)
                out["delay"] = delay(op, c)
        else:
            out["takes"] = 1
        return out

    return start, step


def beside(start, step, gstart, gstep):
    """One unit's state machine `start, step` with a second one beside it, a GUARD: state the first does not keep
    and that decides only whether the unit can take an op (its faults), e.g. an operand a unit holds between two
    instructions, a setting a later instruction reads, a count the hardware checks. gstart(c) -> the guard's
    starting state; gstep(op, role, gstate, c) -> (next guard state, None or why the unit cannot take the op in
    that state: a fault, an abort, or a wait that never ends). The pair's state is (state, guard state); every other
    key of the Step is the first machine's, so the amounts, delays and pairing are unchanged. A guard fault that
    depends on the state makes the declaration say "state_faults" (scheduler.UNIT_OPTIONAL)."""

    def start2(c):
        return (start(c), gstart(c))

    def step2(op, role, state, tok, c):
        inner, gs = state
        out = dict(step(op, role, inner, tok, c))
        ngs, why = gstep(op, role, gs, c)
        out["state"] = (out["state"], ngs)
        if why and not out.get("fault"):
            out["fault"] = why
        return out

    return start2, step2


def width_fault(c, value, allowed, what):
    """None when the elements of the vector `value` are one of the widths `allowed` (bits), else why not: an
    instruction the unit computes at those widths only (a model that checks the vtype's SEW and faults)."""
    bits = c.elem_bits(value)
    if bits in allowed:
        return None
    return "%s: an element of %d bits is not supported (the unit takes %s)" % (
        what, bits, " or ".join("%d" % b for b in allowed))
