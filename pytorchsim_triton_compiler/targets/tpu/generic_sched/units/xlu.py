"""Declaration of the cross-lane unit (tpu::Xlu, cop/examples/tpu/xlu.hpp) for the generic scheduler: data and
small pure functions, no scheduler code. The form is scheduler.UNIT_FIELDS (a state machine). Loaded only when
the run asks (on a machine whose accelerator it names); not loaded, its ops keep their program order (absent).

The model (xlu.hpp), in ELEMENTS:
  push (xlu_push, xlu_push_reduce; push() 190-231): vl elements into the input queue once it has room for all vl
      (205: queue_.available() < vl waits -- so a push of more than tpu_xlu_queue_entries never starts); the queue
      drains into the stages and the buffer with no pop needed (cycle() 121-138: the buffer takes MAX_SLOTS). The
      push joins the open tile ("box": box_.elements += vl, 215). A tile is of one kind: a fold (push_reduce) tile
      takes no push of another kind or width (fits() 180: a fault); a move/exchange tile takes the LAST push's
      operation (box_.operation = field, 214). A tile and a result hold at most MAX_SLOTS = 65535 elements (fits()
      182: a fault).
  A push after a pop forgets the slots no pop took -- unless the tile was a move (keep_; 206-209, 253). So the
      slots an exchange or a fold leaves unpopped at a function's exit are never read (field "forgotten").
  pop (pop() 245-291): the FIRST pop after pushes (left_ == 0) takes the whole open tile: it waits until all its
      elements are in the buffer (261), and makes its result: one slot per element pushed, or vpu_num_lanes slots for
      an exchange (the XU bit; slots() 155) -- a fold makes one per element too; the result leaves the 1-cycle output
      line into the output queue. That pop and the later ones take vl slots each (276); one asking more slots than are
      left is a fault (270-273).
  set_pattern: state the next pushes read (their pattern entries are copied at push time, 216-222): no data. The
      first pop of a move / exchange tile whose operation shuffles ARBITRARY before checks that every push of the
      tile took a pattern (patterned(), exit INVALID_XLU_PATTERN): the state keeps whether a pattern was set and
      whether every push of the open tile came after one.

Ops: the dialect's (xlu.push / push_reduce / pop / set_pattern, which convert-to-vcix encodes), and the
instructions a kernel states through the generic call: xlu_push sf.vc.iv 3 and xlu_pop sf.vc.v.i 1 (Encodings), whose
push carries its operation in the field at 19:15 as the model reads it (xlu.hpp field()), where the dialect's push
carries its mode (to_vcix.XLU_FIELDS gives the same field). The generic call has no ivv form: set_pattern and
push_reduce come only from the dialect.

State machine: (open tile: its pushes, element count, kind; slots left of the last result; whether they survive a
push). Each op's step is the model's -- its faults included: fields() (a fold's kind and width), fits() in both
directions (a fold push on a move/exchange tile, a move/exchange push on a fold tile, a fold of another kind or
width), the 65535 bound, a push larger than the queue. One form is NOT modelled and is a fault of its step (a compile
error, not a guess): the LOAD push (field [4:3] = 3, xlu.hpp:154, 193-203), which puts no element in and forgets no
slot; the compiler's XLU_FIELDS has none today. So the former special fields are gone:
  "unmodelled" (exchange / reduce ops were ORDERED): an exchange's first pop takes the whole tile and makes
      vpu_num_lanes slots; a fold's makes one per element: both are this state machine.
  "admits" (a push of more than the input queue): a fault of that step, in every state.
What an order of the unit ops may change (bind; the scheduler keeps program order's):
  - how many slots a push forgets (a non-move result popped in part: the slots no pop took yet). The count, not
    only whether it forgets: a push placed before a pop that program order gives the result forgets that pop's
    slots too, and the pop then takes the next result's instead (a wrong value, with no fault and the same pop
    count). As many forgotten slots as in program order means every pop of the result that came before the push
    still does;
  - a push of an exchange that would join a tile that is not its own (an exchange's result depends on the whole
    tile: cross() 388-394), or of a fold (elementwise -- a fold folds element k over the lanes, 317-343 -- but its
    slots are forgotten by the next push: a merged tile's later push would forget the earlier tile's slots). A move
    is elementwise (shuffle() 374-386 reads column k) and keeps its slots, so a move push joining the open tile of
    the same operation changes no value: that order stays allowed (as before) -- but the first pop then waits for
    the joined pushes too (a timing the scheduler's clock does not see: it times the pop from the pushes program
    order gives it);
  - a push whose operation differs from the open tile's (the tile would be transformed by the later one).
Timing (delay): a push's elements enter the stages gcd(vl, tpu_xlu_elements_per_cycle) a cycle (223, 132-136), then
tpu_xlu_move_latency_cycles (a move) or tpu_xlu_latency_cycles (an exchange or a fold: head.moves picks the line,
130; box_.moves 210).
Capacity: "elements" = the open tile plus the slots left, at most MAX_SLOTS (no machine key states it). The input
queue is not such a resource: it drains by itself, whatever the pops do, so it bounds no order. Nothing here waits
on a pop; the bound is a fault bound (65535), not a timing one."""

import math

QUEUE, LATENCY, MOVE_LATENCY = "tpu_xlu_queue_entries", "tpu_xlu_latency_cycles", "tpu_xlu_move_latency_cycles"
WIDTH = "tpu_xlu_elements_per_cycle"
MAX_SLOTS = 65535           # xlu.hpp:399 static constexpr uint64_t MAX_SLOTS = UINT16_MAX
LOAD = 3                    # xlu.hpp:154 field [4:3] 3: the push loads the after-pattern

PUSH, POP, SET = "pytorchsim_tpu.xlu.push", "pytorchsim_tpu.xlu.pop", "pytorchsim_tpu.xlu.set_pattern"
REDUCE = "pytorchsim_tpu.xlu.push_reduce"
_ABSENT = {
    PUSH: "cross-lane unit move: modelled only when the run declares the unit (on a machine whose accelerator it names)",
    POP: "cross-lane unit result (of a move or of a reduce): modelled only when the run declares the unit (on a machine whose accelerator it names)",
    SET: "cross-lane unit state the next pushes read: modelled only when the run declares the unit (on a machine whose accelerator it names)",
    REDUCE: "cross-lane unit reduce: modelled only when the run declares the unit (on a machine whose accelerator it names)",
}


def _kind(op, c):
    """(what the tile is, elementwise): ("move", field) / ("exchange", field) by the compiler's XLU_FIELDS bits,
    ("fold", reduce kind, element bits) for push_reduce."""
    if op.name == REDUCE:
        # a fold's slots are elementwise too, but a push after its first pop forgets the slots no pop took (keep_
        # is a move's alone, 253): a later push of a merged tile would forget the earlier tile's slots. Not
        # elementwise for the order, then: its pushes keep their tile
        return ("fold", c.str_attr(op, "kind"), c.elem_bits(op.operands[0])), False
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
        # (xlu.hpp:154, 193-203); this state machine has no such step
        return ("load", field), None
    return (("exchange" if xu else "move"), field), not xu


def _fold_of(kind):
    """The tile's fold as fits() compares it (xlu.hpp:178-181): the fold kind and element width, None for a move or
    an exchange (box_.fold 0)."""
    return kind[1:] if kind and kind[0] == "fold" else None


def _start(c):
    # (tile pushes [(tok, elements)], tile elements, tile kind, tile pushes count, slots left, slots kept,
    #  a pattern was set (pattern_width_ != 0), every push of the open tile took a pattern (before_entries == elements))
    return ((), 0, None, 0, 0, False, False, True)


ARBITRARY = 2               # xlu.hpp: a shuffle stage [4:3] (before) or [1:0] (after) that reads a pattern


def _pattern_fault(kind, patterned):
    """Why the first pop of a move / exchange tile cannot walk its pattern (xlu.hpp patterned(), exit
    INVALID_XLU_PATTERN), or None. The tile's operation is its last push's field: an ARBITRARY before-shuffle needs a
    pattern entry per element pushed (each push takes the set pattern: entries counted only while a pattern is set,
    216) -- every push of the tile must come after a set_pattern; an ARBITRARY after-shuffle needs the after-pattern
    a LOAD push stacks, and LOAD pushes are a fault of this declaration, so it has none."""
    if kind is None or kind[0] == "fold":
        return None
    field = kind[1]
    if field >> 3 == ARBITRARY and not patterned:
        return "xlu pop: the tile's ARBITRARY before-shuffle walks pushes made with no pattern set (xlu.hpp patterned)"
    if field & 3 == ARBITRARY:
        return "xlu pop: the tile's ARBITRARY after-shuffle has no after-pattern (no LOAD push; xlu.hpp patterned)"
    return None


def _step(op, role, state, tok, c):
    box, n, kind, count, left, keep, pset, tpat = state
    if op.name == SET:
        try:
            bits = c.elem_bits(op.operands[0])
        except TypeError:
            bits = 32
        if bits != 32:
            return {"state": state, "fault": "xlu set_pattern: lane numbers are words of 32 bits, not of %d "
                                             "(xlu.hpp fields())" % bits}
        # pattern_width_ = vl (set_pattern 235): from now on every move / exchange push takes it
        return {"state": (box, n, kind, count, left, keep, True, tpat)}
    if role == "push":
        vl = c.need_const(op.operands[-1], "the vl of %s" % op.name)
        queue = c.key(QUEUE)
        if vl > queue:
            return {"state": state, "fault": "a push of %d elements never fits the input queue of %d (%s; xlu.hpp:205 "
                                             "waits for room for all of them)" % (vl, queue, QUEUE)}
        mine, elementwise = _kind(op, c)
        if mine[0] == "load":
            return {"state": state, "fault": "a LOAD-form xlu push (xlu.hpp:154, 193-203) is not modelled by this "
                                             "declaration"}
        if mine[0] == "fold":
            kind_ok = mine[1] in ("max", "min") and mine[2] in (16, 32) or mine[2] == 32
            if not kind_ok:
                return {"state": state, "fault": "xlu push_reduce %s of %d-bit elements: xlu.hpp fields() faults "
                                                 "(f32; max and min also bf16)" % (mine[1], mine[2])}
        if n and _fold_of(kind) != _fold_of(mine):
            # fits(): box_.fold != kind, or a fold of another width -- either direction (a fold push on a move or
            # exchange tile, a move push on a fold tile, a fold of another kind or width)
            return {"state": state, "fault": "a tile of one kind takes a push of another (xlu.hpp:180)"}
        if n + vl > MAX_SLOTS:
            return {"state": state, "fault": "the open tile would hold more than 65535 elements (xlu.hpp:182)"}
        forgets = left if (left and not keep) else 0
        joins = n > 0
        bind = (forgets, joins and (not elementwise or kind != mine))
        nbox = box + ((tok, vl),)
        if tok is None and box and box[-1][0] is None:
            nbox = box[:-1] + ((None, box[-1][1] + vl),)
        # a move's line: the move key, the latency where the machine states none (xlu.hpp:84)
        latency = c.key(MOVE_LATENCY, c.key(LATENCY)) if mine[0] == "move" else c.key(LATENCY)
        # the open tile's pushes all took a pattern: a fold takes none and is never walked by one
        ntpat = (tpat if n else True) and (pset or mine[0] == "fold")
        return {"state": (nbox, n + vl, mine, count + 1, left - forgets, keep if not forgets else False, pset, ntpat),
                "delta": {"elements": vl - forgets}, "parts": ["tile"], "made": 1, "bind": bind,
                "delay": latency + vl // math.gcd(vl, c.key(WIDTH))}
    vl = c.need_const(op.operands[-1], "the vl of a pop")
    if left:
        if vl > left:
            return {"state": state, "short": vl - left,
                    "fault": "xlu pop: %d slots asked, %d left (xlu.hpp:270-273)" % (vl, left)}
        return {"state": (box, n, kind, count, left - vl, keep, pset, tpat), "delta": {"elements": -vl}}
    if not n:
        return {"state": state, "short": vl, "fault": "xlu pop with nothing pushed and no slot left (xlu.hpp:270-273)"}
    why = _pattern_fault(kind, tpat)
    if why:
        return {"state": state, "fault": why}
    out = c.lanes if kind[0] == "exchange" else n
    if vl > out:
        return {"state": state, "short": vl - out,
                "fault": "xlu pop: %d slots asked of a result of %d (xlu.hpp:270-273)" % (vl, out)}
    src = [(t_, "tile", 1.0 if t_ is not None else 0.0) for t_, _ in box]
    return {"state": ((), 0, None, 0, out - vl, kind[0] == "move", pset, True),
            "delta": {"elements": out - vl - n}, "src": src, "takes": count}


def _forgotten(state, c):
    """What of the unit's holdings no later op can read (the declaration's "forgotten"): the slots left of a
    result that is not a move's, with no tile open. The model's next push throws them away before it takes its
    elements (push() 206-209: left_ && !keep_ empties the output queue; keep_ is a move's alone, 253), set_pattern
    does not touch them (234-241), and a pop before any push is a fault of this declaration from `start` (no slot
    left, nothing pushed) -- so no op sequence the declaration accepts from `start` reads them. A move's slots are
    kept by the next push and its first pop takes them (247: pushed = 0 while left_): they are NOT forgotten; nor
    is an open tile (its elements wait for a pop). The stock lowering relies on it: an all-gather pass pushes one
    element, its exchange makes vpu_num_lanes slots, and the pass pops only the chunk it needs
    (lower_xlu_moves._xlu_all_gather); the next pass's push, or the end of the program, drops the rest."""
    box, n, kind, count, left, keep, pset, tpat = state
    return {"elements": left} if left and not keep and not n else {}


def declare(g):
    from ..encoding import encoding
    push, pop = encoding("vcix.iv", 3), encoding("vcix.v.i", 1)
    g.declare_unit({
        "name": "xlu",
        "doc": __doc__,
        "machines": ("pytorchsim_tpuv6e",),
        # xlu_push: sf.vc.iv 3; xlu_pop: sf.vc.v.i 1; xlu_set_pattern / xlu_push_reduce: sf.vc.ivv 3 / 2 (to_vcix)
        "encodings": (push, pop, encoding("vcix.ivv", 3), encoding("vcix.ivv", 2)),
        "ops": {SET: "push", PUSH: "push", REDUCE: "push", POP: "pop", push: "push", pop: "pop"},
        "resources": lambda c, sizes: {"elements": MAX_SLOTS},
        "start": _start,
        "step": _step,
        "forgotten": _forgotten,
    })


def absent(g):
    """The unit is not declared for this run: its ops are in the IR all the same, each ORDERED."""
    g.ORDERED.update(_ABSENT)
