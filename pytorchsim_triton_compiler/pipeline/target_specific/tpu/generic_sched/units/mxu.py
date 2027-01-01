"""Declaration of the matrix unit (tpu::Mxu, Coprocessor examples/tpu/mxu.hpp) for the generic scheduler: data and
small pure functions, no scheduler code. The form is scheduler.UNIT_FIELDS.

The model: tpu_mxu_units arrays (one where the machine file does not say), each an input queue -> a delay line -> one output queue per half of
its columns ("lower", and "upper" when an operand spans two registers, tpu_mxu_registers 2). A vmatmul puts its rows
in its array's input queue (carry_out: it waits while input.available() < rows); a finished word leaves the line only
when EVERY output queue of the array it goes to has room for its rows (Array::flow): both halves', or the lower
half's alone when the weights it computes with hold no upper half of the columns (none of their vmatpushes took a
held vmatprep, nor was a transposed one of the upper columns, since the latch before: mxu.hpp push(), matmul());
a vpop takes vl rows of one half of its
array, and a vpop with [3] (the op's `add`) also vl rows of the same half of the next array (the v6e's vpop.add).
The queues are tpu_mxu_queue_entries rows each (Array::configure). An op names its array by its `array` attribute
(rd[3:0], a vpop's rs2; absent: array 0).

Timing: a vmatmul's rows leave its array's input queue for the line one entry a cycle (Array::flow), an entry being
the rows of its format that enter together (mxu.hpp rows_a_cycle: tpu_mxu_registers times the format's member of
tpu_mxu_macs_per_pe; a single enters as bfloat16 does)
-- rows / rows_a_cycle cycles, which hold the array's input (port ("in", array)): the array's next vmatmul's rows
enter behind them, the other array's do not wait. The vmatmul's delay is those cycles plus the line's
(tpu_mxu_delay_cycles): its last row's result is out then. The input queue's slack: the model takes a vmatmul while
its queue has room for its rows (carry_out) and the rows wait there, so a vmatmul may be issued while the rows before
it still enter -- as many cycles ahead as the rows the queue holds beside its own take to enter, (tpu_mxu_queue_entries
- rows) / rows_a_cycle (the Step's `ahead`): issued no earlier than that, it finds room whatever the core did
meanwhile, and the array's input does not idle while the core issues nothing. Not modelled: the earlier readiness of a
vmatmul's first rows (its pops wait for its last).
A vmatpush holds back its array's next one for the cycles a register the machine states for its format
(tpu_mxu_push_cycles, tpu_mxu_xpose_push_cycles for a transposed one: mxu.hpp push() next_push): the rate ("weights",
array); and a vmatmul that latches for one less (next_latch): the rate ("latch", array). That one waits at the head of
the unit's one instruction queue, and all behind it with it, so its `ahead` does not cover this wait. A vpop holds back
the next of its array, and of the next array with `add`, for tpu_mxu_pop_cycles a register (next_pop): port ("out",
array).

Ops: the dialect's (mxu.prep / push / matmul / pop, which to_vcix encodes), and the instructions a kernel
states through the generic call: vmatmul, vmatpush, vmatprep sf.vc.iv 0, 1, 2 and vpop sf.vc.v.i 2 (Encodings, the
encodings the unit occupies), read as the dialect op to_vcix writes them from (_view: the inverse of
to_vcix._mxu / _mxu_pop, field by field). A vmatpush whose field [4:3] names no half of the depth (0 or 3) has no
dialect op and is a fault of its step, as the model refuses it (mxu.hpp carried).

State machine: one FIFO of rows per (array, half) (unitkit.fifo), and beside it (unitkit.beside) each array's operand
state -- the vmatprep each operand holds (its rows and the kind of its words), whether weights were pushed and
latched, whether they are int8 and whether they hold an upper half of the columns -- which gives the faults of _guard
(mxu.hpp carried()) and the halves a vmatmul's rows go to (_lower_only)."""

import functools
from collections import namedtuple

QUEUE, DELAY, REGISTERS, ARRAYS = "tpu_mxu_queue_entries", "tpu_mxu_delay_cycles", "tpu_mxu_registers", "tpu_mxu_units"
SLOTS = "tpu_mxu_issue_slots"           # pushes a cycle, over the arrays
PUSH_CYCLES, XPOSE_PUSH_CYCLES, POP_CYCLES = "tpu_mxu_push_cycles", "tpu_mxu_xpose_push_cycles", "tpu_mxu_pop_cycles"
MACS = "tpu_mxu_macs_per_pe"            # {member: multiply-accumulates a processing element does a cycle}
FORMAT, INT8, E5M2 = 0x3, 1, 0x10       # mxu.hpp FORMAT, INT8; to_vcix.E5M2_RD carried in the op's format
FP8 = 2                                 # mxu.hpp FP8: the format of the 8-bit floats
ARRAY_ATTR, ADD_ATTR = "array", "add"   # lower_dot's `array` and `add`

_PREP, _PUSH = "pytorchsim_tpu.mxu.prep", "pytorchsim_tpu.mxu.push"
_MATMUL, _POP = "pytorchsim_tpu.mxu.matmul", "pytorchsim_tpu.mxu.pop"
# the dialect's two more ops, each one of the four as the unit takes it: the transposed vmatpush (the same instruction,
# its XPOSE bit set) and the masked vmatprep of weights (vmatprep.subr.msk: its vl is the operand before the rows live)
_PUSH_XPOSE, _PREP_MSK = "pytorchsim_tpu.mxu.push.xpose", "pytorchsim_tpu.mxu.prep.msk"
WEIGHTS, INPUTS = 0, 1


_Op = namedtuple("_Op", "op format array input half xpose latch upper add vl name", defaults=(None,) * 8)
"""What the unit reads of an op (_view): all its Step depends on beside the state."""


def _arrays(c):
    """The machine's arrays: one where its file does not say, as lower_dot builds the stream."""
    return c.key(ARRAYS, 1)


def _halves(c):
    return ("lower", "upper") if c.key(REGISTERS) > 1 else ("lower",)


def _halves_of(lower, c):
    """The halves a vmatmul's rows leave the line to: the array's, or the lower alone (`lower`: _lower_only)."""
    return ("lower",) if lower else _halves(c)


def _lower_only(v, gs, c):
    """Whether a vmatmul's outputs go to the lower half's queue alone in operand state `gs`: on an array of two
    registers, when the weights it computes with -- the staged ones where it latches, else the active -- hold no upper
    half of the columns (mxu.hpp matmul())."""
    a = v.array
    if v.op != _MATMUL or c.key(REGISTERS) < 2 or a >= len(gs):
        return False
    return not (gs[a][6] if v.latch else gs[a][7])


def _res(c, array, half):
    """A resource's name: the half alone on a machine of one array (as the reports had it), else `<array>.<half>`."""
    return half if _arrays(c) == 1 else "%d.%s" % (array, half)


def _view(op, c):
    """The op as the dialect states it, an _Op: its dialect name, "format", "array", and per op "input" (prep),
    "half" (push: FIRST_HALF / SECOND_HALF, or another value [4:3] names no half by) and "xpose" (push), "latch" (matmul),
    "upper" and "add" (pop); its vl (None: not a constant) and the name it is written by. An instruction of the generic
    call is read field by field as to_vcix writes the dialect op: the form and opcode its op (to_vcix.INSTRUCTIONS), the
    field at 19:15 its format bits and its own bits beside them, rd its array (rd[3:0]) and E5M2_RD (a vpop: rs2 its
    array)."""
    from ...to_vcix import ADD, E5M2_RD, FIRST_HALF, FORMAT_BITS, LATCH, PREP_MSK_OPCODE, SECOND, SECOND_HALF, XPOSE
    name = op.name
    # its vl operand: the last, but the masked vmatprep's, whose last is the rows live (words, vl, live)
    of = {"name": name, "vl": c.const(op.operands[1] if name == _PREP_MSK else op.operands[-1])}
    if not name.startswith("vcix."):
        xpose, masked = name == _PUSH_XPOSE, name == _PREP_MSK
        name = _PUSH if xpose else _PREP if masked else name
        of.update(op=name, format=c.int_attr(op, "format"),
                  array=c.int_attr(op, ARRAY_ATTR) if c.has_attr(op, ARRAY_ATTR) else 0)
        if name == _PREP:
            # the masked vmatprep is of weights (to_vcix._mxu_prep_msk: it carries no `input`)
            of["input"] = False if masked else c.bool_attr(op, "input")
        elif name == _PUSH:
            of["half"] = SECOND_HALF if c.bool_attr(op, "second_half") else FIRST_HALF
            of["xpose"] = xpose
        elif name == _MATMUL:
            of["latch"] = c.bool_attr(op, "latch")
        else:
            of["upper"], of["add"] = c.bool_attr(op, "upper"), c.has_attr(op, ADD_ATTR)
        return _Op(**of)
    opcode = c.int_attr(op, "opcode")
    name = _instructions()[(name, opcode)]
    if name == _PREP_MSK:
        rd, formats = c.field(op, "rd"), {o: f for f, o in PREP_MSK_OPCODE.items()}
        return _Op(op=_PREP, format=formats[opcode] | (rd & E5M2_RD), array=rd & (E5M2_RD - 1), input=False, **of)
    imm = c.field(op, "imm")
    if name == _POP:
        return _Op(op=name, format=imm & FORMAT_BITS, array=c.field(op, "rs2"),
                   upper=bool(imm & SECOND), add=bool(imm & ADD), **of)
    rd = c.field(op, "rd")
    of.update(op=name, format=(imm & FORMAT_BITS) | (rd & E5M2_RD), array=rd & (E5M2_RD - 1))
    if name == _PREP:
        of["input"] = bool(imm & SECOND)
    elif name == _PUSH:
        of["half"], of["xpose"] = imm & (FIRST_HALF | SECOND_HALF), bool(imm & XPOSE)
    else:
        of["latch"] = bool(imm & LATCH)
    return _Op(**of)


@functools.lru_cache(maxsize=None)
def _instructions():
    """{(VCIX dialect op, opcode): the dialect op it is written from} of the unit's ops (to_vcix.INSTRUCTIONS)."""
    from ...to_vcix import INSTRUCTIONS
    form, opcodes, _ = INSTRUCTIONS[_PREP_MSK]
    return {**{INSTRUCTIONS[n][:2]: n for n in (_MATMUL, _PUSH, _PREP, _POP)},
            **{(form, opcode): _PREP_MSK for opcode in opcodes}}


def _rows_in_word(fmt):
    """mxu.hpp rows_in_word(field): the rows of one 32-bit word of the format, as lower_dot states them for the
    formats it pushes (ROWS_A_WORD: two bfloat16, four 8-bit values); a format it has no entry for is a single, one
    row a word (a pop's POP_SINGLES)."""
    from ...lower_dot import ROWS_A_WORD
    return ROWS_A_WORD.get(fmt & FORMAT, 1)


def _kind(fmt):
    """mxu.hpp kind(): the format, and E5M2 apart from E4M3."""
    return (fmt & FORMAT) | (4 if fmt & E5M2 else 0)


def _resources(c):
    # Per array and half, what is held whatever the timing: the array's input queue and that half's output queue.
    # The delay line between them is not counted: it stops taking rows once its head waits on a full output queue.
    return {_res(c, a, h): 2 * c.key(QUEUE) for a in range(_arrays(c)) for h in _halves(c)}


def _cells(v, role):
    """What an op uses of the unit one at a time: a push the input side of its array (the operand state, the input
    queue), a pop the output of its array, and with `add` of the next array's. The arrays share neither, so one may be
    ahead of the other. An array's halves share theirs: a row leaves the delay line only where both halves' queues have
    room (mxu.hpp), so pops of one half too far ahead of the other's wait for ever."""
    if role == "push":
        return (("in", v.array),)
    return tuple(("out", a) for a in range(v.array, v.array + (2 if v.add else 1)))


def _vl(v, what):
    if v.vl is None:
        raise ValueError("%s is not a constant: what the op holds is not known" % what)
    return v.vl


def _rows(v):
    """The rows a vmatmul puts in: mxu.hpp carry_out `rows = vl * rows_in_word(field)`."""
    return _vl(v, "the vl of %s" % v.name) * _rows_in_word(v.format)


def _amount(lower, v, role, c):
    a = v.array
    if role == "push":
        # a matmul's rows go through its array's input queue and line into EVERY output queue of the array it goes
        # to (a word leaves the line only when each has room for its rows; _halves_of); a prep / a weight push
        # stages an operand and puts nothing in the queues
        if v.op != _MATMUL:
            return {_res(c, a, h): 0 for h in _halves(c)}
        rows = _rows(v)
        return {_res(c, a, h): rows for h in _halves_of(lower, c)}
    # a pop takes its vl rows from one half of its array, and with `add` as many from that half of the next array
    half = "upper" if v.upper else "lower"
    vl = _vl(v, "the vl of a pop")
    out = {_res(c, a, half): -vl}
    if v.add:
        out[_res(c, a + 1, half)] = -vl
    return out


def _results(lower, v, c):
    """Pops a matmul's results feed where the code does not pair them, for the clock's report alone: rows / vl for each
    half they go to (_halves_of), as pops on the input's registers would take them; the lowering's take as many as fit
    (lower_dot._groups_of)."""
    return len(_halves_of(lower, c)) * _rows_in_word(v.format)


def _rows_a_cycle(fmt, c):
    """mxu.hpp rows_a_cycle(format): the rows of one entry, which enter the line together in one cycle --
    tpu_mxu_registers times the format's member of tpu_mxu_macs_per_pe (a single's is bfloat16's: it is rounded to
    bfloat16 as it enters). Keys the model requires (configure); a format the mapping has no member for the machine
    has not, and the model refuses its op."""
    from ...lower_dot import FORMAT_BF16, MACS_MEMBER
    macs = c.keys().get(MACS)
    member = MACS_MEMBER.get(fmt & FORMAT, MACS_MEMBER[FORMAT_BF16])
    if not isinstance(macs, dict) or member not in macs:
        raise KeyError("the machine description states no %s.%s, which a unit declaration reads" % (MACS, member))
    return c.key(REGISTERS) * int(macs[member])


def _into(v, c):
    """The cycles a vmatmul's rows take to enter its array's line: rows / rows_a_cycle, rounded up."""
    return -(-_rows(v) // _rows_a_cycle(v.format, c))


def _delay(v, c):
    """A vmatmul's rows into the array's line (_into), then the line: tpu_mxu_delay_cycles, a key the model
    requires (configure)."""
    return c.key(DELAY) + _into(v, c)


def _starts(op, role, c):
    """The unit starts its instructions in their order: an array one of its weights, one of its inputs and a vpop a
    cycle, all arrays tpu_mxu_issue_slots of the first two kinds; a vpop with `add` is one of the next array too
    (mxu.hpp start()). For how long one holds back its array's next is its Step's."""
    v = c.read(_view, op)
    out = {"order": (0, 0)}
    if role == "pop":
        return out | {("pop", a): (1, 0) for a in range(v.array, v.array + 1 + v.add)}
    side = "inputs" if v.op == _MATMUL or v.input else "weights"
    return out | {(side, v.array): (1, 0), "push": (1 / c.key(SLOTS), 0)}


def _hold(key, v, c):
    """The cycles a vmatpush or a vpop holds back its array's next: `key`'s of its format, a register."""
    cycles = c.keys().get(key)
    if not isinstance(cycles, dict):
        return 0
    formats = ("f32", "int32") if v.op == _POP else ("f32", "int8", "fp8", "bf16")
    return int(cycles.get(formats[v.format & FORMAT], 0)) * -(-_vl(v, "the vl of %s" % v.name) * 32 // c.vlen_bits)


def _guard_start(c):
    """Each array's operand state (mxu.hpp State): per operand (weights, inputs) what its vmatprep holds (None: not
    held; else (rows or "?" when not a constant, kind)), whether a vmatpush has staged weights, whether a latch made
    them active, whether the staged and the active weights are int8, and whether the staged and the active weights
    hold an upper half of the columns. A fresh array: nothing held, pushed or latched."""
    return tuple((None, None, False, False, False, False, False, False) for _ in range(_arrays(c)))


def _guard(v, role, gs, c):
    """Whether the array can take the op in this operand state (mxu.hpp carried(), checked before carry_out looks
    at any room), and the next state (prep(), push(), matmul()). Faults, each a wait that never ends or an exit:
      - an op of an array the machine has not, a vpop that adds an array past the last (tpu_mxu_units);
      - a vmatprep of an operand whose upper half is still held: it waits for the vmatpush / vmatmul behind it
        (carried: false with no reason) -- a hang;
      - E5M2 (rd[4]) on a format that is no 8-bit float;
      - a vmatprep on an array of one register;
      - a vmatpush whose field names no half of the depth (the generic call's: [4:3] 0, or 3, the unmodelled
        vmatpush3), or the second half of the depth on an array of one register;
      - on an array of two registers, a vmatmul or a transposed vmatpush with no vmatprep of its operand held (a
        vmatpush that is not transposed may take none: it stages no upper columns), or one of other rows or another
        kind of words than the vmatprep held;
      - a vmatmul that latches with no vmatpush ever before it, or one that does not latch with no latch ever before
        it; one whose inputs are int8 and its weights not, or the other way;
      - a vmatmul of more rows than the input queue holds: it waits for room for all of them (carry_out:
        a.input.available() < rows) -- a hang. (Its sibling for capacity, held rows past the queues, is the
        "resources" budget.)
    The SEW checks of carried() are not stated (the compiler writes words of 32 bits), nor the pop's format against
    the rows it takes (a value check, not an order one)."""
    from ...to_vcix import FIRST_HALF, SECOND_HALF
    a = v.array
    n = _arrays(c)
    if a >= n:
        return gs, "%s of array %d, and the machine has %d (%s)" % (v.op, a, n, ARRAYS)
    if role != "push":
        if v.add and a + 1 >= n:
            return gs, "vpop that adds array %d's rows, and the machine has %d (%s)" % (a + 1, n, ARRAYS)
        return gs, None
    held_w, held_i, pushed, latched, staged8, active8, staged_up, active_up = gs[a]
    two = c.key(REGISTERS) > 1
    fmt = v.format
    if fmt & E5M2 and fmt & FORMAT != 2:
        return gs, "%s: rd[4] names E5M2, and format %d is no 8-bit float (mxu.hpp carried)" % (v.op, fmt & FORMAT)
    vl = v.vl
    rows = vl * _rows_in_word(fmt) if vl is not None else "?"
    kind = _kind(fmt)

    def put(state):
        return gs[:a] + (state,) + gs[a + 1:]
    if v.op == _PREP:
        which = INPUTS if v.input else WEIGHTS
        if (held_i if which == INPUTS else held_w) is not None:
            return gs, ("vmatprep of the %s while the vmatprep before it is still held: it waits for a vmatpush / "
                        "vmatmul behind it, for ever (mxu.hpp carried)" % ("inputs" if which else "weights"))
        if not two:
            return gs, "vmatprep on an array of one register: no upper half (mxu.hpp carried)"
        got = (rows, kind)
        return put((held_w, got, pushed, latched, staged8, active8, staged_up, active_up) if which == INPUTS
                   else (got, held_i, pushed, latched, staged8, active8, staged_up, active_up)), None
    which = WEIGHTS if v.op == _PUSH else INPUTS
    held = held_w if which == WEIGHTS else held_i
    what = "vmatpush" if which == WEIGHTS else "vmatmul"
    if which == WEIGHTS and v.half not in (FIRST_HALF, SECOND_HALF):
        return gs, "vmatpush whose field [4:3] (%d) names no half of the depth: 1 or 2 (mxu.hpp carried)" % (
            v.half >> 3)
    if which == WEIGHTS and v.half == SECOND_HALF and not two:
        return gs, "vmatpush of the second half of the depth on an array of one register (mxu.hpp carried)"
    if two:
        if held is None and not (which == WEIGHTS and not v.xpose):
            return gs, "%s with no vmatprep of its upper half held (mxu.hpp carried)" % what
    if two and held is not None:
        if held[0] != "?" and rows != "?" and held[0] != rows:
            return gs, "%s of %s rows, and the vmatprep before it held %s (mxu.hpp carried)" % (what, rows, held[0])
        if held[1] != kind:
            return gs, "%s of words of kind %d, and the vmatprep before it held kind %d (mxu.hpp carried)" % (
                what, kind, held[1])
    int8 = (fmt & FORMAT) == INT8
    if which == WEIGHTS:
        # mxu.hpp push(): the staged weights hold upper columns once a push took a held vmatprep, or was a
        # transposed one of the upper columns
        up = staged_up or (v.half == SECOND_HALF if v.xpose else held is not None)
        return put((None, held_i, True, latched, int8, active8, up, active_up)), None
    latch = v.latch
    if latch and not pushed:
        return gs, "vmatmul that latches with no vmatpush before it (mxu.hpp carried)"
    if not latch and not latched:
        return gs, "vmatmul with no weights latched before it (mxu.hpp carried)"
    weights8 = staged8 if latch else active8
    if weights8 != int8:
        return gs, "vmatmul of %s inputs with %s weights (mxu.hpp carried)" % (
            "int8" if int8 else "float", "int8" if weights8 else "float")
    if rows != "?" and rows > c.key(QUEUE):
        return gs, ("vmatmul of %d rows never enters an input queue of %d (%s; mxu.hpp carry_out waits for room for "
                    "all its rows)" % (rows, c.key(QUEUE), QUEUE))
    return put((held_w, None, pushed, latched or latch, staged8, staged8 if latch else active8,
                False if latch else staged_up, staged_up if latch else active_up)), None


def declare(g):
    from .. import unitkit
    from ..encoding import encoding
    from ..issue_slots import POP, PUSH
    # one FIFO machine per set of halves a vmatmul's rows go to; both keep the same state
    start, step = unitkit.fifo(functools.partial(_amount, False), functools.partial(_results, False), _delay)
    _, step_lower = unitkit.fifo(functools.partial(_amount, True), functools.partial(_results, True), _delay)

    def fifo_step(v, role, state, gs, tok, c):
        # a vpop with `add` takes one result of each of the two arrays it adds (the unpaired clock's FIFO)
        out = (step_lower if _lower_only(v, gs, c) else step)(v, role, state, tok, c)
        if role == "pop" and v.add:
            out["takes"] = 2
        if v.op == _MATMUL:
            # its rows hold its array's input while they enter the line: the array's next vmatmul waits for them
            out["port"], out["interval"] = ("in", v.array), _into(v, c)
            # the input queue takes it while the rows before it still enter (the module's text)
            out["ahead"] = max(0, c.key(QUEUE) - _rows(v)) // _rows_a_cycle(v.format, c)
            if v.latch:
                out["use"] = {("latch", v.array): 1}
        elif v.op == _PUSH:
            wait = _hold(XPOSE_PUSH_CYCLES if v.xpose else PUSH_CYCLES, v, c)
            out["use"] = {("weights", v.array): wait, ("latch", v.array): max(0, wait - 1)}
        elif role == "pop":
            out["port"] = frozenset(("out", a) for a in (v.array, v.array + 1)) if v.add else ("out", v.array)
            out["interval"] = _hold(POP_CYCLES, v, c)
        return out
    # the operand state beside the row FIFOs: its faults, and the halves a vmatmul's rows go to (read before the
    # op changes it, as mxu.hpp matmul() reads it before it latches)
    def start2(c):
        return (start(c), _guard_start(c))

    def of_view(v, role, state, tok, c):
        inner, gs = state
        out = fifo_step(v, role, inner, gs, tok, c)
        ngs, why = c.once(_guard, v, role, gs)
        out["state"] = (out["state"], ngs)
        if why and not out.get("fault"):
            out["fault"] = why
        return out

    def step2(op, role, state, tok, c):
        v = c.read(_view, op)
        # with no push to name, the same op in the same state again: a kernel's trips
        return c.once(of_view, v, role, state, None) if tok is None else of_view(v, role, state, tok, c)
    # vmatmul, vmatpush, vmatprep: sf.vc.iv 0, 1, 2; vpop: sf.vc.v.i 2; the masked vmatprep: sf.vc.xv, an opcode a
    # format (to_vcix.INSTRUCTIONS)
    encodings = {encoding(form, opcode): n for (form, opcode), n in _instructions().items()}
    roles = {_PREP: "push", _PUSH: "push", _MATMUL: "push", _POP: "pop", _PUSH_XPOSE: "push", _PREP_MSK: "push"}
    g.declare_unit({
        "name": "mxu",
        "doc": __doc__,
        "machines": ("pytorchsim_tpuv6e",),
        "encodings": tuple(encodings),
        # the dialect's ops, and the same instructions through the generic call (_view reads them alike)
        "ops": {**roles, **{e: roles[n] for e, n in encodings.items()}},
        # the state machine: one FIFO of rows per array and output half (unitkit.fifo); a push's rows are ready the
        # line's delay after it issues
        "resources": lambda c, sizes: _resources(c),
        # the array's next vmatpush waits a push's cycles, a vmatmul that latches what it staged one less (mxu.hpp
        # push())
        "rates": lambda c: {(what, a): 1 for what in ("weights", "latch") for a in range(_arrays(c))},
        "start": start2,
        "step": step2,
        "starts": _starts,
        "slots": {e: PUSH if roles[n] == "push" else POP for e, n in encodings.items()},
        "cells": lambda op, role, c: _cells(c.read(_view, op), role),
        # a vmatmul the fresh array refuses (no vmatprep held, nothing latched) is taken once they came before it
        "state_faults": True,
    })
