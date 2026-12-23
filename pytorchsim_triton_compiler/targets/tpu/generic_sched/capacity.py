"""The rate, the capacity the scheduler's clock accounts for every unit alike (scheduler.Sched.advance; also the
differential checker's clock, tools/sched_oracle/declcheck/declsim.py). Pure arithmetic: no IR, no unit, no machine.

A RATE is a capacity a cycle (a port, a bus, an issue width, the bytes an output gives a cycle), in any measure (bytes,
elements, instructions). An op states the amount it uses. The ops of one cycle share the cycle's capacity in the
order they reach it; an op whose amount is more than the cycle has left takes what is left and continues into the
following cycles. A rate's state is its frontier: (start of the last cycle anything took, how much of it was taken).
`whole`: the clock's time is cycles (the in-order issue clock), so a cycle starts at an integer; otherwise (a clock of
fixed op costs, whose time is no cycle count) a cycle is the unit of time from the first op that takes of it.
A rate of capacity one whose ops use whole numbers is "the op holds it that many cycles".

What a unit holds (a queue that a pop empties) is not a rate: it is the unit's resources, the Steps' delta against a
budget (scheduler.UNIT_FIELDS)."""

import math

EPS = 1e-9


def _window(front, cap, t, whole):
    """(start of the cycle an op that reaches the rate at t takes from first, what of it is already taken)."""
    if front is None or t >= front[0] + 1 - EPS:
        return (math.floor(t + EPS) if whole else t), 0.0
    ws, used = front
    if used >= cap - EPS:
        return ws + 1, 0.0
    return ws, used


def rate_room(front, cap, t, whole):
    """The earliest time >= t at which an op can start taking of the rate (its cycle has capacity left)."""
    ws, _ = _window(front, cap, t, whole)
    return max(t, ws)


def rate_take(front, cap, amount, t, whole):
    """An op that reaches the rate at t takes `amount` of it. Returns (new frontier, the time it starts taking, the
    end of the cycle in which it takes the last of it)."""
    ws, used = _window(front, cap, t, whole)
    begin = max(t, ws)
    left = cap - used
    if amount <= left + EPS:
        used += amount
    else:
        rest = amount - left
        n = int(math.ceil(rest / cap - EPS))
        ws += n
        used = rest - (n - 1) * cap
    return (ws, used), begin, ws + 1

