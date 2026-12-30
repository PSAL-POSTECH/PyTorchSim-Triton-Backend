"""Declaration of the special-function unit (tpu::Sfu, cop/examples/tpu/sfu.hpp) for the generic scheduler: its EUP
pushes and pops, and its special functions. Data and small pure functions, no scheduler code. The form is
scheduler.UNIT_FIELDS (a state machine).

The model (sfu.hpp): sfu_push queues its registers in the input queue, as many a cycle as it has room for (104-111);
one register a cycle enters a pipeline of tpu_sfu_latency_cycles stages (76); a finished register joins the output
queue, or stays at the pipeline's head while the output queue is full (72-74), and then the whole pipeline stops:
Coprocessor include/cp/pipeline.hpp Pipeline: blocked() = the head is finished; no row ages and none enters while
blocked.
sfu_pop takes a push's registers back in push order (113-123). Both queues are tpu_sfu_queue_registers registers
(configure, 50-58). A push and a special function also take a vector ALU slot of the core for each register (as on a
TPU v6e: tpu-perf-archive runs/v6e/hw/vector_slots/2026-12-28_pallas), a pop one of the results'.

The special functions (verf, vtanh, vsin / vcos / vlog / vatan, vexp: sf.vc.v.iv 0, 1, 2 with the field at 19:15 0..3,
3; sfu.hpp:36-42) are one instruction each: at the head of the unit's in-order queue its group's registers enter the
SAME pipeline, one a cycle, and it leaves the queue once the last has entered (125-126); its rows leave the
pipeline's head whatever the output queue holds (66-71: a special row is popped, not queued) and the last one writes
vd and completes the instruction. Role "sync": its result is a register, no pop.

State machine: one FIFO of registers (unitkit.fifo): pushes add their registers, pops take the oldest. What it
holds is bounded by what the unit is GUARANTEED to hold whatever the timing ("resources"). Beside it (unitkit.beside)
a stateless guard: a push or pop whose elements are not 16 or 32 bits is a fault (sfu.hpp head(): supported()). A
special function reads the FIFO and leaves it as it was (_special)."""

from collections import namedtuple

QUEUE, LATENCY = "tpu_sfu_queue_registers", "tpu_sfu_latency_cycles"
WIDTH = "tpu_sfu_issue_width"       # instructions a cycle, one push of them at most
EUP_POPS = "pytorchsim_tpu.eup_pops"   # lower_math.EUP_POPS


# What a push or a pop states: the registers it moves, its register group (cp::group_size; sfu.hpp:95, 105-118), why the
# unit does not take their elements, None when it does, and the pops that take a push's registers back.
_Moved = namedtuple("_Moved", "group why pops")


def _moved(op, c):
    pop = len(op.results) > 0
    value = op.results[0] if pop else op.operands[0]
    # one pop takes one push's registers back, as the lowering pops them; or as many pops as the push states
    return _Moved(c.register_group(value), _width_why(c, value, "pop" if pop else "push"),
                  c.int_attr(op, EUP_POPS) if c.has_attr(op, EUP_POPS) else 1)


def _amount(moved, role, c):
    return {"registers": moved.group if role == "push" else -moved.group}


def _resources(c, sizes):
    """The input queue and the output queue (2 x tpu_sfu_queue_registers), and the stalled pipeline's guaranteed
    share between them (unitkit.stalling_line: the generic argument, with the pops' sizes in it; counted by the body
    as every unit's line is). The pipeline is tpu_sfu_latency_cycles stages, one register a cycle
    (configure 50-58: eup_.configure(latency, 1)).
    The special functions share this pipeline (the argument's "NOT covered"), and the claim still holds with them:
    a special's registers enter the line only in a cycle the input queue has none to give (sfu.hpp cycle(): the
    input queue moves into the line before the head instruction acts, 76-77, and the line takes one a cycle), and a
    special heads only after the push before it has queued all its registers (in-order queue, 104-111); so the
    registers of one push stay next to each other in the line ((a), (b) of the argument), and a special's rows,
    which never wait at the head (66-71), take no place a stalled push's count relies on. What a special itself
    needs is _special's fault."""
    from .. import unitkit
    q = c.key(QUEUE)
    # probe: the line's share left out -- a push into a unit that holds more than its two queues waits for the
    # line to take registers from the input queue, and the core waits with it
    return {"registers": (2 * q, 0)}


def _width(moved, role, gs, c):
    """sfu_push and sfu_pop take f32 and bf16: sfu.hpp head() faults on any other SEW (supported()) in every state, so
    the guard keeps no state."""
    return gs, moved.why


def _width_why(c, value, role):
    from .. import unitkit
    return unitkit.width_fault(c, value, (16, 32), "sfu_" + role)


# The special functions by (opcode, field at 19:15): the compiler's own table (to_vcix.SFU_ENCODINGS, the model's
# encodings VERF .. VEXP; the dialect op of function fn is to_vcix.SFU_OP + fn); the model's mask reads the field only
# for opcode 2 (FUNCTION_FIELD, sfu.hpp:38-41). WIDE: the functions that also take 64-bit elements (sfu.hpp:170, vlog
# and vatan).
WIDE = ("log", "atan")
FIELD_OPCODE = 2


def _functions():
    """{dialect op name: function} of the special functions (to_vcix.SFU_ENCODINGS)."""
    from ...to_vcix import SFU_ENCODINGS, SFU_OP
    return {SFU_OP + fn: fn for fn in SFU_ENCODINGS}


def _function(op, c):
    """The special function an op computes: its dialect op's (_functions), or for the instruction (sf.vc.v.iv
    through the generic call, within _encodings) the one of its opcode and, for FIELD_OPCODE, its field."""
    from ...to_vcix import SFU_ENCODINGS
    fn = _functions().get(op.name)
    if fn is not None:
        return fn
    opcode = c.int_attr(op, "opcode")
    return next(fn for fn, (o, imm) in SFU_ENCODINGS.items()
                if o == opcode and (opcode != FIELD_OPCODE or imm == c.field(op, "imm")))


def _held(state):
    """Registers pushed and not popped, in the FIFO's state (unitkit.fifo's chunks)."""
    fifo, _ = state
    return sum(left for _, chunks in fifo for _, left, _ in chunks)


def _special(op, state, c):
    """A special function's Step. It reads the FIFO, changes nothing (no register of it is queued or popped:
    sfu.hpp:66-71, 125-126), and:
      fault  - an element width it does not compute: 16 or 32 bits, 64 for vlog / vatan (supported(), 152-157;
               head() faults, 96-98);
             - more registers pushed and not popped than the output queue holds (tpu_sfu_queue_registers): the
               special's registers cannot be sure to enter the line. The line stops for ever once a pushed register
               is finished at its head with the output queue full (cp::Pipeline blocked()); with at most a queue's
               worth outstanding the output queue holds them all and the line never stops, with more it may
               (whether the special's registers got in first is a matter of timing) and the pop that would free it
               is behind the special in the in-order queue. Refused, not timed: a declaration states what holds
               whatever the timing;
      limit  - that number, so no push passes ahead of the special and takes the unit past it;
      delay  - its last register enters the line `group` cycles after its first and leaves it tpu_sfu_latency_cycles
               later (one a cycle: configure, eup_.configure(latency, 1)), then it completes (66-71);
      interval - the unit's head takes its registers one a cycle and takes no other instruction until the last is
               in (125-126): `group` cycles."""
    from .. import unitkit
    value = op.results[0]
    group = c.register_group(value)
    fn = _function(op, c)
    widths = (16, 32, 64) if fn in WIDE else (16, 32)
    why = unitkit.width_fault(c, value, widths, "the special function " + fn)
    q = c.key(QUEUE)
    if not why and _held(state) > q:
        why = ("the special function %s with %g registers pushed and not popped: more than the output queue holds "
               "(%s = %d), so the line may stop with a pushed register at its head and the special's registers "
               "behind it, waiting for a pop that comes after it (sfu.hpp:66-77, 125)" % (fn, _held(state), QUEUE, q))
    return {"state": state, "delay": c.key(LATENCY) + group, "interval": group, "limit": {"registers": q}, "fault": why}


def _starts(op, role, c):
    """tpu_sfu_issue_width instructions a cycle leave the unit's queue in their order, one push of them at most (sfu.hpp
    cycle()): when the input queue has room for its registers, which enter the line one a cycle behind those already
    there; a special function's enter it from the head."""
    head = (1 / c.key(WIDTH), 0)
    if role == "pop":
        return {"head": head}
    if role == "push":
        group = c.register_group(op.operands[0])
        return {"head": head, "push": (1, 0), "line": (group, max(0, c.key(QUEUE) - group))}
    group = c.register_group(op.results[0])
    return {"head": (group, 0), "line": (group, 0)}


def _encodings():
    """The special functions' instructions, by opcode, from to_vcix.SFU_ENCODINGS: sf.vc.v.iv of each opcode, with
    the field values of its functions for FIELD_OPCODE (the one opcode whose mask reads the field)."""
    from ..encoding import encoding
    from ...to_vcix import SFU_ENCODINGS
    imms = {}
    for opcode, imm in SFU_ENCODINGS.values():
        imms.setdefault(opcode, set()).add(imm)
    return tuple(encoding("vcix.v.iv", o, imm=tuple(sorted(imms[o]))) if o == FIELD_OPCODE
                 else encoding("vcix.v.iv", o) for o in sorted(imms))


def declare(g):
    from .. import unitkit
    from ..encoding import encoding
    from ..issue_slots import ARITHMETIC, POP
    start, step = unitkit.fifo(
        _amount, lambda moved, c: moved.pops,
        # its last register enters c.registers cycles after its first (one a cycle), then the stages
        lambda moved, c: c.key(LATENCY) + moved.group)
    # the element width check beside the FIFO (unitkit.beside; a guard with no state)
    start, step = unitkit.beside(start, step, lambda c: (), _width)

    def step2(op, role, state, tok, c):
        return _special(op, state, c) if role == "sync" else step(c.read(_moved, op), role, state, tok, c)
    # sfu_push: sf.vc.vv 3; sfu_pop: sf.vc.v.x 3 (to_vcix._eup_push / _eup_pop)
    push, pop = encoding("vcix.vv", 3), encoding("vcix.v.x", 3)
    ops = {"pytorchsim_tpu.eup.push": "push", "pytorchsim_tpu.eup.pop": "pop", push: "push", pop: "pop"}
    # the special functions: the dialect's ops, and the instructions a kernel states through the generic call
    ops.update({name: "sync" for name in _functions()})
    ops.update({e: "sync" for e in _encodings()})
    g.declare_unit({
        "name": "eup",
        "doc": __doc__,
        "machines": ("pytorchsim_tpuv6e",),
        # beside them the special functions sf.vc.v.iv 0..3 (to_vcix._sfu; sfu.hpp VERF .. VEXP)
        "encodings": (push, pop) + _encodings(),
        "ops": ops,
        "slots": {**dict.fromkeys((push, *_encodings()), ARITHMETIC), pop: POP},
        "resources": _resources,
        "start": start,
        "step": step2,
        "starts": _starts,
        # a special function takes nothing from the FIFO and leaves it as it was: what it needs of it is its Step's
        # limit
        "cells": {**unitkit.FIFO_CELLS, "sync": ("special",)},
        # The reference scheduler's critical set leaves out its EUP pushes and EupResult by opcode
        # (llo_scheduler.md section 3, IsCriticalNode: opcodes 0x12c..0x13e and 0x152); every special function there
        # is such a push. Why it does is not known (scheduler.UNIT_OPTIONAL "ordering").
        "ordering": "on_demand",
    })
