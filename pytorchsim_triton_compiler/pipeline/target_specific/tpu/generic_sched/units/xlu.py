"""Declaration of the cross-lane unit (tpu::Xlu, cop/examples/tpu/xlu.hpp) for the generic scheduler: data and
small pure functions, no scheduler code. The form is scheduler.UNIT_FIELDS (a state machine). Loaded only when
the run asks (on a machine whose accelerator it names); not loaded, its ops are opaque, or refused where a loaded
unit occupies the instruction to_vcix writes one as (scheduler.clash).

The model (Coprocessor examples/tpu/xlu.hpp at 347d636; the v6e holds tpu_xlu_units of them, unit u taking the
pushes whose rd[3:0] is u, the pops whose rs2 is u and the push_reduce whose field's [3] is u (units 0 and 1: the
field has that one bit), unit 0 alone set_pattern), in ELEMENTS -- an
element is one value in every lane, vpu_num_lanes x bits / 8 bytes:
  push (xlu_push, xlu_push_reduce; push()): vl elements into the input queue once it has room for all vl
      (input_.available() < vl waits -- so a push of more than tpu_xlu_input_entries never starts); the queue drains
      into the stages and the buffer with no pop needed (cycle(): the buffer takes MAX_SLOTS). The push joins the open
      tile ("box": box_.elements += vl). A tile is of one kind: a fold (push_reduce) tile takes no push of another
      kind or width (check_fit(): a fault); a move/exchange tile takes the LAST push's operation (box_.operation =
      field). A tile and a result hold at most MAX_SLOTS = 65535 elements (check_fit(): a fault). A push whose rd[4]
      is set, or a push_reduce whose field's [4] is (the dialect's `last` of either), closes its tile (last(),
      close()); a tile no push closes closes at a pop.
  Elements of more than 32 bits are a fault of every XLU instruction (check_fields(): the unit takes 8, 16 and 32);
      set_pattern takes 32-bit words only; push_reduce folds f32, max and min also bf16.
  A push after a pop forgets the slots no pop took -- unless the result was a move's (keep_; push(): left_ &&
      !keep_). So the slots an exchange or a fold leaves unpopped at a function's exit are never read (field
      "forgotten").
  close(): the closed tile's result is one slot per element pushed, or vpu_num_lanes slots for an exchange (the XU
      bit; slots()) -- a fold makes one per element too; a result larger than the output queue
      (tpu_xlu_output_entries) is a fault. make() makes the oldest closed result once all its elements are in the
      buffer and the output queue has room for all its slots; it leaves the 1-cycle output line into the output
      queue.
  pop (pop()): the FIRST pop after pushes (left_ == 0) starts on the oldest closed result, or closes the open tile
      when none is closed; that pop and the later ones take vl slots each; one asking more slots than are left is a
      fault. The pops of a cycle together take at most tpu_xlu_bytes_per_cycle bytes of the output queue (out_bytes_).
  set_pattern: state the next pushes read (their pattern entries are copied at push time): no data. A tile whose
      operation shuffles ARBITRARY before is checked when it closes that every push of the tile took a pattern
      (check_pattern(), exit INVALID_XLU_PATTERN): the state keeps whether a pattern was set and whether every push of
      the open tile came after one.
  XLU.bytes_in (TPUV6E_XLU<u>.bytes_in on the v6e) counts the bytes that enter the stages, capacity
      tpu_xlu_bytes_per_cycle a cycle.

Ops: the dialect's (xlu.push / push_reduce / pop / set_pattern, which to_vcix encodes), and the
instructions a kernel states through the generic call: xlu_push sf.vc.iv 3 and xlu_pop sf.vc.v.i 1 (Encodings), whose
push carries its operation in the field at 19:15 as the model reads it (xlu.hpp, cp::rs1), where the dialect's push
carries its mode (to_vcix.XLU_FIELDS gives the same field). The generic call has no ivv form: set_pattern and
push_reduce, sf.vc.ivv 3 and 2, are met as instructions only behind llc (allocated_units).

State machine: per unit (the declaration's instance: no XLU's op reads or changes another's), (open tile: its pushes,
element count, kind; closed results not yet popped; slots left of the last result; whether they survive a push). Each
op's step is the model's -- its faults included: check_fields()
(an element over 32 bits, a fold's kind and width), check_fit() in both directions (a fold push on a move/exchange
tile, a move/exchange push on a fold tile, a fold of another kind or width), the 65535 bound, a push larger than the
input queue, a result larger than the output queue. One form is NOT modelled and is a fault of its step (a compile
error, not a guess): the LOAD push (field [4:3] = 3, loads()), which puts no element in and forgets no slot; the
compiler's XLU_FIELDS has none today.
What an order of the unit ops may change (bind; the scheduler keeps program order's):
  - how many slots a push forgets (a non-move result popped in part: the slots no pop took yet), and of which
    result: how many closed ones wait behind it. A push placed before a pop that program order gives the result
    forgets that pop's slots too, and one placed among an earlier result's pops forgets that one's, maybe as many;
    a pop then takes the next result's instead (a wrong value, with no fault and the same pop count);
  - a push of an exchange that would join a tile that is not its own (an exchange's result depends on the whole
    tile), or of a fold (elementwise -- a fold folds element k over the lanes -- but its slots are forgotten by the
    next push: a merged tile's later push would forget the earlier tile's slots). A move is elementwise (its shuffle
    reads column k) and keeps its slots, so a move push joining the open tile of the same operation changes no
    value: that order stays allowed -- but the first pop then waits for the joined pushes too (a timing the
    scheduler's clock does not see: it times the pop from the pushes program order gives it);
  - a push whose operation differs from the open tile's (the tile would be transformed by the later one).
Timing, in the model's rate (rate(bits) = tpu_xlu_bytes_per_cycle / (vpu_num_lanes x bits / 8) elements a cycle,
at least one 32-bit element, as configure() requires):
  - a push's elements enter the stages gcd(vl, rate(bits)) a cycle (push(): Element.group; cycle() moves one group
    of the input queue's head a cycle): vl / gcd(vl, rate) cycles, which hold this XLU's input (port ("in", u)); then
    the line of the tile's kind: tpu_xlu_move_latency_cycles (a move), tpu_xlu_fold_latency_cycles (a fold),
    tpu_xlu_exchange_32bit_latency_cycles / tpu_xlu_exchange_16bit_latency_cycles (an exchange of 32- / 16-bit
    elements). The push's delay is the line's latency plus those cycles;
  - a pop takes vl x (vpu_num_lanes x bits / 8) bytes of this XLU's output, a RATE of tpu_xlu_bytes_per_cycle
    bytes a cycle ("rates": ("out", u)): the pops of one cycle share it, and a pop larger than what its cycle has
    left continues into the next cycles (pop(): out_bytes_). Its register is ready at the end of the cycle that
    gives it its last byte (no other delay).
  Where this differs from the model (not modelled, listed): the model's input takes one line's elements while
  another line holds any (cycle(): `others`), a wait between pushes of different kinds the port does not see; the
  model's pops share the rate in whole elements (a cycle's last bytes too few for one element of the pop are left),
  here in bytes; and the declared delay is the line's latency and the input's cycles, which the model's first pop
  passes by some cycles more (its queues' and output line's cycles).
Capacity ("resources"):
  - "elements" = the open tile plus the slots left, at most MAX_SLOTS (no machine key states it): a fault bound
    (65535), not a timing one;
  - "out<u>" = XLU u's output queue, tpu_xlu_output_entries slots: the op that closes a tile (a last push, or a first
    pop) adds the result's slots, a pop takes its vl, a push that forgets slots takes what it forgets (_forgotten:
    slots no op reads stay in the queue until then). The model takes a closing push whose result finds the queue full
    and makes the result once the earlier result's pops have freed room (make()); the budget does not let that order
    through: a result closes only when the queue holds it beside what earlier results have left. A result larger than
    the queue is a fault (_close).
  The input queue is no resource: it drains by itself, whatever the pops do, so it bounds no order (a push larger
  than it is a fault)."""

import math

QUEUE, LATENCY, MOVE_LATENCY = "tpu_xlu_input_entries", "tpu_xlu_fold_latency_cycles", "tpu_xlu_move_latency_cycles"
MAX_SLOTS = 65535           # xlu.hpp MAX_SLOTS = UINT16_MAX
MAX_BITS = 32               # xlu.hpp check_fields(): the unit takes elements of 8, 16 and 32 bits
LOAD = 3                    # xlu.hpp LOAD: field [4:3] 3, the push loads the after-pattern

PUSH, POP, SET = "pytorchsim_tpu.xlu.push", "pytorchsim_tpu.xlu.pop", "pytorchsim_tpu.xlu.set_pattern"
REDUCE = "pytorchsim_tpu.xlu.push_reduce"


def _kind(op, c):
    """(what the tile is, elementwise): ("move", field) / ("exchange", field) by the compiler's XLU_FIELDS bits,
    ("fold", reduce kind, element bits) for push_reduce."""
    if _is(op, REDUCE, c):
        # a fold's slots are elementwise too, but a push after its first pop forgets the slots no pop took (keep_
        # is a move's alone, push()): a later push of a merged tile would forget the earlier tile's slots. Not
        # elementwise for the order, then: its pushes keep their tile
        from ...to_vcix import XLU_REDUCE_FIELD
        kind = (c.str_attr(op, "kind") if op.name == REDUCE
                else {field: k for k, field in XLU_REDUCE_FIELD.items()}.get(c.field(op, "imm") & 7))
        return ("fold", kind, c.elem_bits(op.operands[0])), False
    if op.name == PUSH:
        from ...to_vcix import XLU_FIELDS
        pre, xu, post = XLU_FIELDS[c.str_attr(op, "mode")]
        field = (pre << 3) | (xu << 2) | post
    else:
        # the instruction (the generic call's xlu_push): its field at 19:15, as xlu.hpp reads it
        field = c.field(op, "imm")
        pre, xu = field >> 3, (field >> 2) & 1
    if pre == LOAD:
        # a LOAD push (field [4:3] = 3) puts no element in: it stacks the after-pattern and forgets no slot
        # (xlu.hpp loads(), push()); this state machine has no such step
        return ("load", field), None
    return (("exchange" if xu else "move"), field), not xu


def _fold_of(kind):
    """The tile's fold as check_fit() compares it (xlu.hpp): the fold kind and element width, None for a move or
    an exchange (box_.fold 0)."""
    return kind[1:] if kind and kind[0] == "fold" else None


UNITS_KEY, RESULT_KEY = "tpu_xlu_units", "tpu_xlu_output_entries"
BYTES = "tpu_xlu_bytes_per_cycle"
EXCHANGE_LATENCY, EXCHANGE16_LATENCY = "tpu_xlu_exchange_32bit_latency_cycles", "tpu_xlu_exchange_16bit_latency_cycles"
UNIT_ATTR, LAST_ATTR, LAST_RD = "unit", "last", 0x10     # xlu_move.UNIT_ATTR / LAST_ATTR, to_vcix.XLU_LAST_RD


FOLD_UNITS = 2      # xlu.hpp Xlu(): push_reduce's field has one bit for its unit, so units 0 and 1 fold


def _is(op, name, c):
    """Whether `op` is the dialect's op `name`, or the instruction to_vcix writes that as, a sf.vc.ivv."""
    from ...to_vcix import INSTRUCTIONS
    return op.name == name or (op.name == "vcix.ivv" and c.int_attr(op, "opcode") == INSTRUCTIONS[name][1])


def _unit(op, c):
    """The XLU an op is for: its `unit` (the dialect's push, pop and push_reduce), else rd[3:0] of the instruction
    xlu_push, the field's [3] of xlu_push_reduce, rs2 of xlu_pop; 0 for set_pattern (unit 0 alone takes it: xlu.hpp
    Xlu())."""
    if op.name in (PUSH, POP, SET, REDUCE):
        return c.int_attr(op, UNIT_ATTR) if op.name != SET and c.has_attr(op, UNIT_ATTR) else 0
    if op.name == "vcix.ivv":
        return c.field(op, "imm") >> 3 & 1 if _is(op, REDUCE, c) else 0
    return c.field(op, "rd") & (LAST_RD - 1) if op.name == "vcix.iv" else c.field(op, "rs2")


def _last(op, c):
    """Whether the push closes its tile (xlu.hpp last(): rd[4] of xlu_push, the field's [4] of xlu_push_reduce --
    the dialect's `last` of either; a tile no push closes closes at a pop)."""
    if op.name in (PUSH, REDUCE):
        return c.has_attr(op, LAST_ATTR)
    return bool(c.field(op, "rd" if op.name == "vcix.iv" else "imm") & LAST_RD)


def _rate(c, bits):
    """Elements of `bits` bits a cycle into the stages and out to the pops (xlu.hpp rate()): tpu_xlu_bytes_per_cycle
    over an element of every lane (element_bytes(); a width of 0 is read as 32). At least 1 for elements of at most
    32 bits, since the model refuses a rate under one 32-bit element a cycle."""
    return c.key(BYTES) // _element_bytes(c, bits)


def _element_bytes(c, bits):
    """Bytes of one element of every lane (xlu.hpp element_bytes(); a width of 0 is read as 32)."""
    return c.lanes * (bits or 32) // 8


def _latency(c, kind, bits):
    """The stage line a tile's elements take (xlu.hpp Line: the fold's, the move's, the exchange's by element
    width)."""
    if kind[0] == "move":
        return c.key(MOVE_LATENCY)
    if kind[0] == "fold":
        return c.key(LATENCY)
    return c.key(EXCHANGE16_LATENCY) if bits == 16 else c.key(EXCHANGE_LATENCY)


def _too_wide(bits):
    """check_fields(): the fault of an element over 32 bits, or None."""
    if bits > MAX_BITS:
        return "xlu: elements of %d bits; the unit takes 8, 16 and 32 (xlu.hpp check_fields())" % bits
    return None


# One unit's state: (open tile pushes [(tok, elements)], open tile elements, its kind, its push count, every push of
# the open tile took a pattern (before_entries == elements), a pattern was set (pattern_width_ != 0; unit 0's alone
# can be), closed results not yet started [(slots, kept, src, pushes)], slots left of the result the pops are on,
# whether a push keeps them).
_FRESH = ((), 0, None, 0, True, False, (), 0, False)


def _start(c):
    # one entry per XLU the machine has (tpu_xlu_units, which the v6e's numbered units require)
    return tuple(_FRESH for _ in range(c.key(UNITS_KEY)))


ARBITRARY = 2               # xlu.hpp: a shuffle stage [4:3] (before) or [1:0] (after) that reads a pattern


def _pattern_fault(kind, patterned):
    """Why the tile cannot be walked by its pattern when it closes (xlu.hpp check_pattern(), exit INVALID_XLU_PATTERN),
    or None. The tile's operation is its last push's field: an ARBITRARY before-shuffle needs a pattern entry per
    element pushed (each push takes the set pattern: entries counted only while a pattern is set) -- every push of
    the tile must come after a set_pattern; an ARBITRARY after-shuffle needs the after-pattern a LOAD push stacks,
    and LOAD pushes are a fault of this declaration, so it has none."""
    if kind is None or kind[0] == "fold":
        return None
    field = kind[1]
    if field >> 3 == ARBITRARY and not patterned:
        return "xlu: the tile's ARBITRARY before-shuffle walks pushes made with no pattern set (xlu.hpp check_pattern)"
    if field & 3 == ARBITRARY:
        return "xlu: the tile's ARBITRARY after-shuffle has no after-pattern (no LOAD push; xlu.hpp check_pattern)"
    return None


def _close(u, c):
    """The unit's open tile closed (xlu.hpp close()): (new unit state, the change of elements held, fault). Its
    result: vpu_num_lanes slots for an exchange, one per element pushed else; a result the output queue
    (tpu_xlu_output_entries) can never hold is a fault."""
    box, n, kind, count, tpat, pset, closed, left, keep = u
    why = _pattern_fault(kind, tpat)
    if why:
        return u, 0, why
    out = c.lanes if kind[0] == "exchange" else n
    if out > c.key(RESULT_KEY):
        return u, 0, "xlu: a result of %d slots, and the output queue holds %d (%s)" % (out, c.key(RESULT_KEY),
                                                                                       RESULT_KEY)
    src = tuple((t_, "tile", 1.0 if t_ is not None else 0.0) for t_, _ in box)
    res = (out, kind[0] == "move", src, count)
    return ((), 0, None, 0, True, pset, closed + (res,), left, keep), out - n, None


def _step(op, role, state, tok, c):
    k = _unit(op, c)
    if k >= len(state):
        return {"state": state, "fault": "an op of XLU %d on a machine of %d (%s)" % (k, len(state), UNITS_KEY)}
    box, n, kind, count, tpat, pset, closed, left, keep = state[k]

    def put(u):
        return state[:k] + (u,) + state[k + 1:]

    if _is(op, SET, c):
        try:
            bits = c.elem_bits(op.operands[0])
        except TypeError:
            bits = 32
        if bits != 32:
            return {"state": state, "fault": _too_wide(bits) or "xlu set_pattern: lane numbers are words of 32 bits, "
                                             "not of %d (xlu.hpp check_fields())" % bits}
        # pattern_width_ = vl (set_pattern): from now on every move / exchange push of unit 0 takes it
        return {"state": put((box, n, kind, count, tpat, True, closed, left, keep))}
    if role == "push":
        vl = c.need_const(op.operands[-1], "the vl of %s" % op.name)
        queue = c.key(QUEUE)
        if vl > queue:
            return {"state": state, "fault": "a push of %d elements never fits the input queue of %d (%s; xlu.hpp "
                                             "waits for room for all of them)" % (vl, queue, QUEUE)}
        mine, elementwise = _kind(op, c)
        if mine[0] == "load":
            return {"state": state, "fault": "a LOAD-form xlu push (xlu.hpp loads()) is not modelled by this "
                                             "declaration"}
        if mine[0] == "fold" and k >= FOLD_UNITS:
            return {"state": state, "fault": "xlu push_reduce on XLU %d: units 0 and 1 fold (its field has one bit "
                                             "for the unit; xlu.hpp Xlu())" % k}
        if mine[0] == "fold":
            kind_ok = mine[1] in ("max", "min") and mine[2] in (16, 32) or mine[2] == 32
            if not kind_ok:
                return {"state": state, "fault": "xlu push_reduce %s of %d-bit elements: xlu.hpp check_fields() faults "
                                                 "(f32; max and min also bf16)" % (mine[1], mine[2])}
        if n and _fold_of(kind) != _fold_of(mine):
            # check_fit(): a tile of one kind takes no push of another, in either direction
            return {"state": state, "fault": "a tile of one kind takes a push of another (xlu.hpp check_fit())"}
        if n + vl > MAX_SLOTS:
            return {"state": state, "fault": "the open tile would hold more than 65535 elements (xlu.hpp "
                                             "check_fit())"}
        # a push forgets what the pops' result has left unless it is a move's (push(): left_ && !keep_)
        forgets = left if (left and not keep) else 0
        joins = n > 0
        bind = (forgets, forgets and len(closed), joins and (not elementwise or kind != mine))
        nbox = box + ((tok, vl),)
        if tok is None and box and box[-1][0] is None:
            nbox = box[:-1] + ((None, box[-1][1] + vl),)
        try:
            bits = c.elem_bits(op.operands[0])
        except (TypeError, IndexError):
            bits = 32
        if _too_wide(bits):
            return {"state": state, "fault": _too_wide(bits)}
        ntpat = (tpat if n else True) and (pset or mine[0] == "fold")
        u = (nbox, n + vl, mine, count + 1, ntpat, pset, closed, left - forgets, keep if not forgets else False)
        grow, made = 0, 0
        if _last(op, c):
            u, grow, why = _close(u, c)
            if why:
                return {"state": state, "fault": why}
            made = u[6][-1][0]
        into = vl // math.gcd(vl, _rate(c, bits))
        # the push's elements hold this XLU's input that long: its next push waits for them (the input queue's slack
        # is not counted), the other XLU's does not
        return {"state": put(u), "delta": _delta(k, vl - forgets + grow, made - forgets), "parts": ["tile"],
                "made": 1, "bind": bind, "delay": _latency(c, mine, bits) + into, "port": ("in", k), "interval": into}
    vl = c.need_const(op.operands[-1], "the vl of a pop")
    try:
        bits = c.elem_bits(op.results[0])
    except (TypeError, IndexError):
        bits = 32
    if _too_wide(bits):
        return {"state": state, "fault": _too_wide(bits)}
    # the pop's slots come out of this XLU's output, tpu_xlu_bytes_per_cycle bytes a cycle shared by the pops of the
    # cycle (the other XLU's output is its own)
    timed = {"use": {("out", k): vl * _element_bytes(c, bits)}}
    if left:
        if vl > left:
            return {"state": state, "short": vl - left,
                    "fault": "xlu pop: %d slots asked, %d left (xlu.hpp pop())" % (vl, left)}
        return dict({"state": put((box, n, kind, count, tpat, pset, closed, left - vl, keep)),
                     "delta": _delta(k, -vl, -vl)}, **timed)
    grow, made = 0, 0
    u = state[k]
    if not closed:
        if not n:
            return {"state": state, "short": vl,
                    "fault": "xlu pop with nothing pushed and no slot left (xlu.hpp pop())"}
        # a first pop with no closed result closes the open tile (as before units were numbered)
        u, grow, why = _close(u, c)
        if why:
            return {"state": state, "fault": why}
        # the result this pop closes enters the output queue before the pop takes it
        made = u[6][-1][0]
    box, n, kind, count, tpat, pset, closed, _, _ = u
    out, kept, src, pushes = closed[0]
    if vl > out:
        return {"state": state, "short": vl - out,
                "fault": "xlu pop: %d slots asked of a result of %d (xlu.hpp pop())" % (vl, out)}
    return dict({"state": put((box, n, kind, count, tpat, pset, closed[1:], out - vl, kept)),
                 "delta": _delta(k, grow - vl, made - vl), "src": list(src), "takes": pushes}, **timed)


def _out(k):
    """The resource of XLU k's output queue."""
    return "out%d" % k


def _delta(k, elements, out):
    """A Step's delta: the change of "elements" and of XLU k's output queue."""
    d = {"elements": elements}
    if out:
        d[_out(k)] = out
    return d


def _forgotten(state, c):
    """What of the units' holdings no later op can read (the declaration's "forgotten"): per unit, the slots left
    of a result that is not a move's, with no tile open and no closed result waiting. The model's next push of that
    unit throws them away before it takes its elements (push(): left_ && !keep_), set_pattern does not touch them,
    and a pop with nothing pushed is a fault of this declaration -- so no op sequence the declaration accepts from
    `start` reads them. A move's slots are kept by the next push; an open tile or a closed result waits for a pop.
    The stock lowering relies on it: an all-gather pass pushes one element, its exchange makes vpu_num_lanes slots,
    and the pass pops only the chunk it needs (lower_xlu_moves._xlu_all_gather); the next pass's push, or the end of
    the program, drops the rest. They stay in the unit's output queue too, until that push."""
    lost = {_out(k): u[7] for k, u in enumerate(state) if u[7] and not u[8] and not u[1] and not u[6]}
    if lost:
        lost["elements"] = sum(lost.values())
    return lost


def declare(g):
    from .. import issue_slots, unitkit
    from ..encoding import encoding
    push, pop = encoding("vcix.iv", 3), encoding("vcix.v.i", 1)
    pattern, reduce = encoding("vcix.ivv", 3), encoding("vcix.ivv", 2)
    g.declare_unit({
        "name": "xlu",
        "doc": __doc__,
        "machines": ("pytorchsim_tpuv6e",),
        # xlu_push: sf.vc.iv 3; xlu_pop: sf.vc.v.i 1; xlu_set_pattern / xlu_push_reduce: sf.vc.ivv 3 / 2 (to_vcix)
        "encodings": (push, pop, pattern, reduce),
        "slots": {**dict.fromkeys((push, pattern, reduce), issue_slots.PUSH), pop: issue_slots.POP},
        "ops": {SET: "push", PUSH: "push", REDUCE: "push", POP: "pop",
                pattern: "push", push: "push", reduce: "push", pop: "pop"},
        # the open tile and the slots left; each XLU's output queue of result slots
        "resources": lambda c, sizes: dict({"elements": MAX_SLOTS},
                                           **{_out(u): c.key(RESULT_KEY) for u in range(c.key(UNITS_KEY))}),
        # each XLU's output: its bytes a cycle
        "rates": lambda c: {("out", u): c.key(BYTES) for u in range(c.key(UNITS_KEY))},
        "start": _start,
        "step": _step,
        # the pushes share the open tile and the pattern, the pops the output queues' heads
        "cells": unitkit.FIFO_CELLS,
        "instance": _unit,
        "forgotten": _forgotten,
        # a closing push faults or not by the state it meets: an ARBITRARY before-shuffle closing a tile is a fault
        # in start (no pattern set) and taken after a set_pattern (_close -> _pattern_fault)
        "state_faults": True,
    })

