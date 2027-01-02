"""Declaration of the cross-lane unit (tpu::Xlu, cop/examples/tpu/xlu.hpp) for the generic scheduler: data and
small pure functions, no scheduler code. The form is scheduler.UNIT_FIELDS (a state machine). Loaded only when
the run asks (on a machine whose accelerator it names); not loaded, its ops are opaque, or refused where a loaded
unit occupies the instruction to_vcix writes one as (scheduler.clash).

The model (Coprocessor examples/tpu/xlu.hpp at 929b994; the v6e holds tpu_xlu_units of them, unit u taking the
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
      set_pattern takes 32-bit words only; push_reduce folds f32, max, min and sum also bf16 (this declaration
      refuses the bf16 sum, which no lowering makes).
  A push leaves the slots no pop took, of any result, in the output queue; the next pops take them first (push(),
      pop()). So a result is popped whole, or the unit is left holding it.
  close(): the closed tile's result is one slot per element pushed, or vpu_num_lanes slots for an exchange (the XU
      bit; slots()) -- a fold makes one per element too; a result larger than the output queue
      (tpu_xlu_output_entries) is a fault. make() makes the oldest closed result once all its elements are in the
      buffer and the output queue has room for all its slots; each slot enters the queue once its push has passed
      the stages.
  pop (pop()): the FIRST pop after pushes (left_ == 0) starts on the oldest closed result, or closes the open tile
      when none is closed; that pop and the later ones take vl slots each; one asking more slots than are left is a
      fault. A pop whose slots are all there ends in one cycle, and the output passes tpu_xlu_bytes_per_cycle bytes a
      cycle: the unit's next pop takes its slots once those of the pops before leave some (out_bytes_).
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
element count, kind; closed results not yet popped; the slots left of the last result, by the push each waits for).
Each op's step is the model's -- its faults included: check_fields() (an element over 32 bits, a fold's kind and
width), check_fit() in both directions (a fold push on a move/exchange
tile, a move/exchange push on a fold tile, a fold of another kind or width), the 65535 bound, a push larger than the
input queue, a result larger than the output queue. The LOAD push (field [4:3] = 3, loads()) puts no
element in: it adds its vl entries to the open tile's after-pattern, of which a tile that shuffles ARBITRARY after needs
one a slot when it closes (check_pattern()).
What an order of the unit ops may change (bind; the scheduler keeps program order's):
  - a push of an exchange that would join a tile that is not its own (an exchange's result depends on the whole
    tile). A move and a fold are elementwise (a move's shuffle reads column k, a fold folds element k over the lanes),
    so such a push joining the open tile of the same operation changes no value: that order stays allowed -- but the
    first pop then waits for the joined pushes too (a timing the scheduler's clock does not see: it times the pop from
    the pushes program order gives it);
  - a push whose operation differs from the open tile's (the tile would be transformed by the later one);
  - a LOAD push, wherever it stands: one that joins an open tile that does not shuffle ARBITRARY after goes with that
    tile when it closes, and the shuffle it is for finds none; so does one whose entries such a tile would take.
  A push that joins nothing has a bind too (False, not None): put before the pop that closes the tile in front, it would
  join that tile.
Timing, in the model's rate (rate(bits) = tpu_xlu_bytes_per_cycle / (vpu_num_lanes x bits / 8) elements a cycle,
at least one 32-bit element, as configure() requires):
  - a push's elements enter the stages gcd(vl, rate(bits)) a cycle (push(): Element.group; cycle() moves one group
    of the input queue's head a cycle): vl / gcd(vl, rate) cycles, which hold this XLU's input (port ("in", u)); then
    the line of the tile's kind: tpu_xlu_move_latency_cycles (a move), tpu_xlu_fold_latency_cycles (a fold),
    tpu_xlu_exchange_32bit_latency_cycles / tpu_xlu_exchange_16bit_latency_cycles (an exchange of 32- / 16-bit
    elements). The push's delay is the line's latency, which the model counts from its first element, and a slot waits
    for its own push alone (make(): slot i, for the push of element i, a slot past the elements for the last), once the
    whole tile is in: a pop's src is the pushes of its slots, and a first pop's also the tile's last push, of which it
    may take nothing (share 0: an order, no wait for its delay);
  - a pop's register is ready 1 cycle after its issue once its slots are there (libtpu's latency of a v6e XLU's
    result pop), and it holds this XLU's output (port ("out", u)) for vl x (vpu_num_lanes x bits / 8) /
    tpu_xlu_bytes_per_cycle cycles: the unit's next pop waits that long, the core does not (pop(): out_bytes_).
  Where this differs from the model (not modelled, listed; each a wait the declaration does not see):
  - between pushes of different kinds: a numbered unit starts elements down another line only the cycles its
    tpu_xlu<u>_conflict_cycles states after the last ones entered; where none are stated, once the others are empty
    (clear_for());
  - a fold's elements enter at tpu_xlu_fold_elements_per_cycle of their width (fold_rate_), not at rate(bits);
  - a result's first pop waits until all elements of its last push are in the buffer (make()): share 0 only puts the
    pop behind that push;
  - a pop comes some cycles after the declared delay (its queues' cycles).
Capacity ("resources"):
  - "elements" = the open tile plus the slots left, at most MAX_SLOTS (no machine key states it): a fault bound
    (65535), not a timing one;
  - "out<u>" = XLU u's output queue, tpu_xlu_output_entries slots: the op that closes a tile (a last push, or a first
    pop) adds the result's slots, a pop takes its vl. The model takes a closing push whose result finds the queue full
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
        from ...to_vcix import XLU_REDUCE_FIELD
        kind = (c.str_attr(op, "kind") if op.name == REDUCE
                else {field: k for k, field in XLU_REDUCE_FIELD.items()}.get(c.field(op, "imm") & 7))
        return ("fold", kind, c.elem_bits(op.operands[0])), True
    if op.name == PUSH:
        from ...to_vcix import XLU_FIELDS
        pre, xu, post = XLU_FIELDS[c.str_attr(op, "mode")]
        field = (pre << 3) | (xu << 2) | post
    else:
        # the instruction (the generic call's xlu_push): its field at 19:15, as xlu.hpp reads it
        field = c.field(op, "imm")
        pre, xu = field >> 3, (field >> 2) & 1
    if pre == LOAD:
        # a LOAD push (field [4:3] = 3) puts no element in: it stacks the after-pattern (xlu.hpp loads(), push())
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


# One unit's state: (open tile pushes [(tok, elements)], open tile elements, its kind, every push of
# the open tile took a pattern (before_entries == elements), a pattern was set (pattern_width_ != 0; unit 0's alone
# can be), closed results not yet started [their slots], the slots left of the result the pops are on, the entries
# of the open tile's after-pattern (after_entries)), slots being [(tok, how many wait for that push, how many of its
# did)].
_FRESH = ((), 0, None, True, False, (), (), 0)


def _start(c):
    # one entry per XLU the machine has (tpu_xlu_units, which the v6e's numbered units require)
    return tuple(_FRESH for _ in range(c.key(UNITS_KEY)))


ARBITRARY = 2               # xlu.hpp: a shuffle stage [4:3] (before) or [1:0] (after) that reads a pattern


def _shuffles_after(kind):
    """Whether a tile of `kind` reads the entries of its LOAD pushes; any other drops them when it closes."""
    return kind[0] != "fold" and kind[1] & 3 == ARBITRARY


def _pattern_fault(kind, patterned, entries, out):
    """Why the tile cannot be walked by its pattern when it closes (xlu.hpp check_pattern(), exit INVALID_XLU_PATTERN),
    or None. The tile's operation is its last push's field: an ARBITRARY before-shuffle needs a pattern entry per
    element pushed (each push takes the set pattern: entries counted only while a pattern is set) -- every push of
    the tile must come after a set_pattern; an ARBITRARY after-shuffle needs one of the `entries` LOAD pushes stacked
    per slot of its `out`."""
    if kind is None or kind[0] == "fold":
        return None
    field = kind[1]
    if field >> 3 == ARBITRARY and not patterned:
        return "xlu: the tile's ARBITRARY before-shuffle walks pushes made with no pattern set (xlu.hpp check_pattern)"
    if _shuffles_after(kind) and entries != out:
        return ("xlu: the tile's ARBITRARY after-shuffle walks %d slots by %d pattern entries (xlu.hpp "
                "check_pattern)" % (out, entries))
    return None


def _close(u, c):
    """The unit's open tile closed (xlu.hpp close()): (new unit state, the change of elements held, fault). Its
    result: vpu_num_lanes slots for an exchange, one per element pushed else; a result the output queue
    (tpu_xlu_output_entries) can never hold is a fault."""
    box, n, kind, tpat, pset, closed, left, entries = u
    out = c.lanes if kind[0] == "exchange" else n
    why = _pattern_fault(kind, tpat, entries, out)
    if why:
        return u, 0, why
    if out > c.key(RESULT_KEY):
        return u, 0, "xlu: a result of %d slots, and the output queue holds %d (%s)" % (out, c.key(RESULT_KEY),
                                                                                       RESULT_KEY)
    slots, held = [], 0
    for i, (t_, vl) in enumerate(box):
        of = min(vl, out - held) if i < len(box) - 1 else out - held
        slots.append((t_, of, of))
        held += of
    return ((), 0, None, True, pset, closed + (tuple(slots),), left, 0), out - n, None


def _take(slots, vl):
    """`vl` of `slots` taken: (the src of the pop that takes them, the pushes whose first slot it takes, the rest)."""
    src, begun, rest = [], 0, list(slots)
    while vl or rest and not rest[0][1]:
        t_, left, of = rest[0]
        n = min(vl, left)
        src.append((t_, "tile", n / of if of and t_ is not None else 0.0))
        begun += left == of
        vl -= n
        rest[:1] = [(t_, left - n, of)] if left > n else []
    return src, begun, tuple(rest)


def _step(op, role, state, tok, c):
    k = _unit(op, c)
    if k >= len(state):
        return {"state": state, "fault": "an op of XLU %d on a machine of %d (%s)" % (k, len(state), UNITS_KEY)}
    box, n, kind, tpat, pset, closed, left, entries = state[k]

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
        return {"state": put((box, n, kind, tpat, True, closed, left, entries))}
    if role == "push":
        vl = c.need_const(op.operands[-1], "the vl of %s" % op.name)
        queue = c.key(QUEUE)
        if vl > queue:
            return {"state": state, "fault": "a push of %d elements never fits the input queue of %d (%s; xlu.hpp "
                                             "waits for room for all of them)" % (vl, queue, QUEUE)}
        mine, elementwise = _kind(op, c)
        if mine[0] == "load":
            if c.elem_bits(op.operands[0]) != 32:
                return {"state": state,
                        "fault": "xlu: a LOAD push takes lane numbers as words of 32 bits (xlu.hpp push())"}
            bind = "joins" if n and not _shuffles_after(kind) else "opens"
            return {"state": put((box, n, kind, tpat, pset, closed, left, entries + vl)), "bind": bind}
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
        # never None, which says that no order changes what the push does: behind llc, where no walk compares binds,
        # it could then pass the pop that closes the tile in front, and join it (allocated_units._chains)
        bind = bool(n and (not elementwise or kind != mine) or entries and not _shuffles_after(mine))
        nbox = box + ((tok, vl),)
        try:
            bits = c.elem_bits(op.operands[0])
        except (TypeError, IndexError):
            bits = 32
        if _too_wide(bits):
            return {"state": state, "fault": _too_wide(bits)}
        ntpat = (tpat if n else True) and (pset or mine[0] == "fold")
        u = (nbox, n + vl, mine, ntpat, pset, closed, left, entries)
        grow, made = 0, 0
        if _last(op, c):
            u, grow, why = _close(u, c)
            if why:
                return {"state": state, "fault": why}
            made = _slots(u[5][-1])
        into = vl // math.gcd(vl, _rate(c, bits))
        # the push's elements hold this XLU's input that long: its next push waits for them (the input queue's slack
        # is not counted), the other XLU's does not
        return {"state": put(u), "delta": _delta(k, vl + grow, made), "parts": ["tile"],
                "made": 1, "bind": bind, "delay": _latency(c, mine, bits), "port": ("in", k), "interval": into}
    vl = c.need_const(op.operands[-1], "the vl of a pop")
    try:
        bits = c.elem_bits(op.results[0])
    except (TypeError, IndexError):
        bits = 32
    if _too_wide(bits):
        return {"state": state, "fault": _too_wide(bits)}
    # the pop's bytes hold this XLU's output (the other XLU's is its own); its register is ready a cycle after its issue
    timed = {"delay": 1, "port": ("out", k), "interval": vl * _element_bytes(c, bits) / c.key(BYTES)}
    if left:
        if vl > _slots(left):
            return {"state": state, "short": vl - _slots(left),
                    "fault": "xlu pop: %d slots asked, %d left (xlu.hpp pop())" % (vl, _slots(left))}
        src, begun, rest = _take(left, vl)
        return dict({"state": put((box, n, kind, tpat, pset, closed, rest, entries)), "delta": _delta(k, -vl, -vl),
                     "src": src, "takes": begun}, **timed)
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
        made = _slots(u[5][-1])
    box, n, kind, tpat, pset, closed, _, entries = u
    out, last = _slots(closed[0]), closed[0][-1][0]
    if vl > out:
        return {"state": state, "short": vl - out,
                "fault": "xlu pop: %d slots asked of a result of %d (xlu.hpp pop())" % (vl, out)}
    src, begun, rest = _take(closed[0], vl)
    if last is not None and all(t_ != last for t_, _, _ in src):
        src.append((last, "tile", 0.0))
    return dict({"state": put((box, n, kind, tpat, pset, closed[1:], rest, entries)),
                 "delta": _delta(k, grow - vl, made - vl), "src": src, "takes": begun}, **timed)


def _slots(slots):
    """How many slots `slots` are."""
    return sum(n for _, n, _ in slots)


def _out(k):
    """The resource of XLU k's output queue."""
    return "out%d" % k


def _delta(k, elements, out):
    """A Step's delta: the change of "elements" and of XLU k's output queue."""
    d = {"elements": elements}
    if out:
        d[_out(k)] = out
    return d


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
        "start": _start,
        "step": _step,
        # the pushes share the open tile and the pattern, the pops the output queues' heads
        "cells": unitkit.FIFO_CELLS,
        "instance": _unit,
        # a closing push faults or not by the state it meets: an ARBITRARY before-shuffle closing a tile is a fault
        # in start (no pattern set) and taken after a set_pattern (_close -> _pattern_fault)
        "state_faults": True,
    })

