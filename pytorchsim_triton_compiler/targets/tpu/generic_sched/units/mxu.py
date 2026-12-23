"""Declaration of the matrix unit (tpu::Mxu, Coprocessor examples/tpu/mxu.hpp) for the generic scheduler: data and
small pure functions, no scheduler code. The form is scheduler.UNIT_FIELDS.

The model: tpu_mxu_units arrays (a key the model requires), each an input queue -> a delay line -> one output queue per half of
its columns ("lower", and "upper" when an operand spans two registers, tpu_mxu_registers 2). A vmatmul puts its rows
in its array's input queue (carry_out: it waits while input.available() < rows); a finished word leaves the line only
when EVERY output queue of the array it goes to has room for its rows (Array::flow): both halves', or the lower
half's alone for a vmatmul with [3] (the op's `lower`: an N pair with no upper tile, whose upper half no vpop
takes); a vpop takes vl rows of one half of its
array, and a vpop with [3] (the op's `add`) also vl rows of the same half of the next array (the v6e's vpop.add).
The queues are tpu_mxu_queue_entries rows each (Array::configure). An op names its array by its `array` attribute
(rd[3:0], a vpop's rs2; absent: array 0).

Timing: a vmatmul's rows leave its array's input queue for the line one entry a cycle (Array::flow), an entry being
the rows of its format that enter together (mxu.hpp rows_a_cycle: a word of two bfloat16 rows under
tpu_mxu_word_a_cycle, else a row; int8 tpu_mxu_int8_macs_per_pe times that; 8-bit floats tpu_mxu_fp8_rows_a_cycle)
-- rows / rows_a_cycle cycles, which hold the array's input (port ("in", array)): the array's next vmatmul's rows
enter behind them, the other array's do not wait. The vmatmul's delay is those cycles plus the line's
(tpu_mxu_delay_cycles): its last row's result is out then. The input queue's slack: the model takes a vmatmul while
its queue has room for its rows (carry_out) and the rows wait there, so a vmatmul may be issued while the rows before
it still enter -- as many cycles ahead as the rows the queue holds beside its own take to enter, (tpu_mxu_queue_entries
- rows) / rows_a_cycle (the Step's `ahead`): issued no earlier than that, it finds room whatever the core did
meanwhile, and the array's input does not idle while the core issues nothing. Not modelled: the earlier readiness of a
vmatmul's first rows (its pops wait for its last).

Ops: the dialect's (mxu.prep / push / matmul / pop, which convert-to-vcix encodes), and the instructions a kernel
states through the generic call: vmatmul, vmatpush, vmatprep sf.vc.iv 0, 1, 2 and vpop sf.vc.v.i 2 (Encodings, the
encodings the unit occupies), read as the dialect op convert-to-vcix writes them from (_view: the inverse of
to_vcix._mxu / _mxu_pop, field by field). A vmatpush whose field [4:3] names no half of the depth (0 or 3) has no
dialect op and is a fault of its step, as the model refuses it (mxu.hpp carried).

State machine: one FIFO of rows per (array, half) (unitkit.fifo), and beside it (unitkit.beside) each array's operand
state -- the vmatprep each operand holds (its rows and the kind of its words), whether weights were pushed and
latched and whether they are int8 -- whose only effect is the faults of _guard (mxu.hpp carried())."""

import functools

QUEUE, DELAY, REGISTERS, ARRAYS = "tpu_mxu_queue_entries", "tpu_mxu_delay_cycles", "tpu_mxu_registers", "tpu_mxu_units"
WORD, INT8_MACS, FP8_ROWS = "tpu_mxu_word_a_cycle", "tpu_mxu_int8_macs_per_pe", "tpu_mxu_fp8_rows_a_cycle"
FORMAT, INT8, E5M2 = 0x3, 1, 0x10       # mxu.hpp FORMAT, INT8; to_vcix.E5M2_RD carried in the op's format
FP8 = 2                                 # mxu.hpp FP8: the format of the 8-bit floats
ARRAY_ATTR, ADD_ATTR = "array", "add"   # lower_matmul.ARRAY_ATTR, ADD_ATTR
LOWER_ATTR = "lower"                    # mxu.matmul's: its outputs go to the lower half's queue alone

_PREP, _PUSH = "pytorchsim_tpu.mxu.prep", "pytorchsim_tpu.mxu.push"
_MATMUL, _POP = "pytorchsim_tpu.mxu.matmul", "pytorchsim_tpu.mxu.pop"
WEIGHTS, INPUTS = 0, 1


def _arrays(c):
    return c.key(ARRAYS)


def _halves(c):
    return ("lower", "upper") if c.key(REGISTERS) > 1 else ("lower",)


def _halves_of(v, c):
    """The halves a vmatmul's rows leave the line to: the array's, or the lower alone (its `lower`)."""
    return ("lower",) if v["lower"] else _halves(c)


def _res(c, array, half):
    """A resource's name: the half alone on a machine of one array (as the reports had it), else `<array>.<half>`."""
    return half if _arrays(c) == 1 else "%d.%s" % (array, half)


def _view(op, c):
    """The op as the dialect states it: {"op": its dialect name, "format", "array", and per op "input" (prep),
    "half" (push: FIRST_HALF / SECOND_HALF, or another value [4:3] names no half by), "latch" and "lower" (matmul),
    "upper" and "add" (pop)}. An instruction of the generic call is read field by field as to_vcix writes the dialect op: the
    form and opcode its op (to_vcix.INSTRUCTIONS), the field at 19:15 its format bits and its own bits beside them,
    rd its array (rd[3:0]) and E5M2_RD (a vpop: rs2 its array)."""
    from ...to_vcix import ADD, E5M2_RD, FIRST_HALF, FORMAT_BITS, LATCH, LOWER, SECOND, SECOND_HALF
    name = op.name
    if not name.startswith("vcix."):
        v = {"op": name, "format": c.int_attr(op, "format"),
             "array": c.int_attr(op, ARRAY_ATTR) if c.has_attr(op, ARRAY_ATTR) else 0}
        if name == _PREP:
            v["input"] = c.bool_attr(op, "input")
        elif name == _PUSH:
            v["half"] = SECOND_HALF if c.bool_attr(op, "second_half") else FIRST_HALF
        elif name == _MATMUL:
            v["latch"], v["lower"] = c.bool_attr(op, "latch"), c.has_attr(op, LOWER_ATTR)
        else:
            v["upper"], v["add"] = c.bool_attr(op, "upper"), c.has_attr(op, ADD_ATTR)
        return v
    name = _instructions()[(name, c.int_attr(op, "opcode"))]
    imm = c.field(op, "imm")
    if name == _POP:
        return {"op": name, "format": imm & FORMAT_BITS, "array": c.field(op, "rs2"),
                "upper": bool(imm & SECOND), "add": bool(imm & ADD)}
    rd = c.field(op, "rd")
    v = {"op": name, "format": (imm & FORMAT_BITS) | (rd & E5M2_RD), "array": rd & (E5M2_RD - 1)}
    if name == _PREP:
        v["input"] = bool(imm & SECOND)
    elif name == _PUSH:
        v["half"] = imm & (FIRST_HALF | SECOND_HALF)
    else:
        v["latch"], v["lower"] = bool(imm & LATCH), bool(imm & LOWER)
    return v


@functools.lru_cache(maxsize=None)
def _instructions():
    """{(VCIX dialect op, opcode): the dialect op it is written from} of the unit's ops (to_vcix.INSTRUCTIONS)."""
    from ...to_vcix import INSTRUCTIONS
    return {INSTRUCTIONS[n][:2]: n for n in (_MATMUL, _PUSH, _PREP, _POP)}


def _array(op, c):
    return _view(op, c)["array"]


def _rows_in_word(fmt):
    """mxu.hpp rows_in_word(field): format 3 (two bfloat16) 2 rows a word, 1 and 2 (four 8-bit values) 4, 0 (a
    single) 1."""
    f = fmt & FORMAT
    return 2 if f == 3 else 4 if f else 1


def _kind(fmt):
    """mxu.hpp kind(): the format, and E5M2 apart from E4M3."""
    return (fmt & FORMAT) | (4 if fmt & E5M2 else 0)


def _resources(c):
    # Per array and half, what is held whatever the timing: the array's input queue and that half's output queue.
    # The delay line between them is not counted: it stops taking rows once its head waits on a full output queue.
    return {_res(c, a, h): 2 * c.key(QUEUE) for a in range(_arrays(c)) for h in _halves(c)}


def _rows(op, c):
    """The rows a vmatmul puts in: mxu.hpp carry_out `rows = vl * rows_in_word(field)`."""
    return c.need_const(op.operands[-1], "the vl of %s" % op.name) * _rows_in_word(_view(op, c)["format"])


def _amount(op, role, c):
    v = _view(op, c)
    a = v["array"]
    if role == "push":
        # a matmul's rows go through its array's input queue and line into EVERY output queue of the array it goes
        # to (a word leaves the line only when each has room for its rows; _halves_of); a prep / a weight push
        # stages an operand and puts nothing in the queues
        if v["op"] != _MATMUL:
            return {_res(c, a, h): 0 for h in _halves(c)}
        rows = _rows(op, c)
        return {_res(c, a, h): rows for h in _halves_of(v, c)}
    # a pop takes its vl rows from one half of its array, and with `add` as many from that half of the next array
    half = "upper" if v["upper"] else "lower"
    vl = c.need_const(op.operands[-1], "the vl of a pop")
    out = {_res(c, a, half): -vl}
    if v["add"]:
        out[_res(c, a + 1, half)] = -vl
    return out


def _results(op, c):
    """Pops a matmul's results feed where the code does not pair them: each half hands its rows out a register
    (vl rows) a pop, as the lowering pops them -- rows / vl pops a half it goes to (_halves_of)."""
    v = _view(op, c)
    return len(_halves_of(v, c)) * _rows_in_word(v["format"])


def _rows_a_cycle(fmt, c):
    """mxu.hpp rows_a_cycle(format): the rows of one entry, which enter the line together in one cycle -- int8 a
    word's two (tpu_mxu_word_a_cycle; else one) times tpu_mxu_int8_macs_per_pe, an 8-bit float
    tpu_mxu_fp8_rows_a_cycle under tpu_mxu_word_a_cycle (else one), bfloat16 and singles (rounded to bfloat16 as
    they enter) a word's two under it, else one. Keys the model requires (configure)."""
    f = fmt & FORMAT
    word = bool(c.key(WORD))
    if f == INT8:
        return (2 if word else 1) * c.key(INT8_MACS)
    if f == FP8:
        return c.key(FP8_ROWS) if word else 1
    return 2 if word else 1


def _into(op, c):
    """The cycles a vmatmul's rows take to enter its array's line: rows / rows_a_cycle, rounded up."""
    return -(-_rows(op, c) // _rows_a_cycle(_view(op, c)["format"], c))


def _delay(op, c):
    """A vmatmul's rows into the array's line (_into), then the line: tpu_mxu_delay_cycles, a key the model
    requires (configure)."""
    return c.key(DELAY) + _into(op, c)


def _guard_start(c):
    """Each array's operand state (mxu.hpp State): per operand (weights, inputs) what its vmatprep holds (None: not
    held; else (rows or "?" when not a constant, kind)), whether a vmatpush has staged weights, whether a latch made
    them active, and whether the staged and the active weights are int8. A fresh array: nothing held, pushed or
    latched."""
    return tuple((None, None, False, False, False, False) for _ in range(_arrays(c)))


def _guard(op, role, gs, c):
    """Whether the array can take the op in this operand state (mxu.hpp carried(), checked before carry_out looks
    at any room), and the next state (prep(), push(), matmul()). Faults, each a wait that never ends or an exit:
      - an op of an array the machine has not, a vpop that adds an array past the last (tpu_mxu_units);
      - a vmatprep of an operand whose upper half is still held: it waits for the vmatpush / vmatmul behind it
        (carried: false with no reason) -- a hang;
      - E5M2 (rd[4]) on a format that is no 8-bit float;
      - a vmatprep on an array of one register;
      - a vmatpush whose field names no half of the depth (the generic call's: [4:3] 0, or 3, the unmodelled
        vmatpush3), or the second half of the depth on an array of one register;
      - on an array of two registers, a vmatpush / vmatmul with no vmatprep of its operand held, or of other rows
        or another kind of words than the vmatprep held;
      - a vmatmul whose outputs go to the lower half alone ([3]) on an array of one register;
      - a vmatmul that latches with no vmatpush ever before it, or one that does not latch with no latch ever before
        it; one whose inputs are int8 and its weights not, or the other way;
      - a vmatmul of more rows than the input queue holds: it waits for room for all of them (carry_out:
        a.input.available() < rows) -- a hang. (Its sibling for capacity, held rows past the queues, is the
        "resources" budget.)
    The SEW checks of carried() are not stated (the compiler writes words of 32 bits), nor the pop's format against
    the rows it takes (a value check, not an order one)."""
    from ...to_vcix import FIRST_HALF, SECOND_HALF
    v = _view(op, c)
    a = v["array"]
    n = _arrays(c)
    if a >= n:
        return gs, "%s of array %d, and the machine has %d (%s)" % (v["op"], a, n, ARRAYS)
    if role != "push":
        if v["add"] and a + 1 >= n:
            return gs, "vpop that adds array %d's rows, and the machine has %d (%s)" % (a + 1, n, ARRAYS)
        return gs, None
    held_w, held_i, pushed, latched, staged8, active8 = gs[a]
    two = c.key(REGISTERS) > 1
    fmt = v["format"]
    if fmt & E5M2 and fmt & FORMAT != 2:
        return gs, "%s: rd[4] names E5M2, and format %d is no 8-bit float (mxu.hpp carried)" % (v["op"], fmt & FORMAT)
    vl = c.const(op.operands[-1])
    rows = vl * _rows_in_word(fmt) if vl is not None else "?"
    kind = _kind(fmt)

    def put(state):
        return gs[:a] + (state,) + gs[a + 1:]
    if v["op"] == _PREP:
        which = INPUTS if v["input"] else WEIGHTS
        if (held_i if which == INPUTS else held_w) is not None:
            return gs, ("vmatprep of the %s while the vmatprep before it is still held: it waits for a vmatpush / "
                        "vmatmul behind it, for ever (mxu.hpp carried)" % ("inputs" if which else "weights"))
        if not two:
            return gs, "vmatprep on an array of one register: no upper half (mxu.hpp carried)"
        got = (rows, kind)
        return put((held_w, got, pushed, latched, staged8, active8) if which == INPUTS
                   else (got, held_i, pushed, latched, staged8, active8)), None
    which = WEIGHTS if v["op"] == _PUSH else INPUTS
    held = held_w if which == WEIGHTS else held_i
    what = "vmatpush" if which == WEIGHTS else "vmatmul"
    if which == WEIGHTS and v["half"] not in (FIRST_HALF, SECOND_HALF):
        return gs, "vmatpush whose field [4:3] (%d) names no half of the depth: 1 or 2 (mxu.hpp carried)" % (
            v["half"] >> 3)
    if which == WEIGHTS and v["half"] == SECOND_HALF and not two:
        return gs, "vmatpush of the second half of the depth on an array of one register (mxu.hpp carried)"
    if two:
        if held is None:
            return gs, "%s with no vmatprep of its upper half held (mxu.hpp carried)" % what
        if held[0] != "?" and rows != "?" and held[0] != rows:
            return gs, "%s of %s rows, and the vmatprep before it held %s (mxu.hpp carried)" % (what, rows, held[0])
        if held[1] != kind:
            return gs, "%s of words of kind %d, and the vmatprep before it held kind %d (mxu.hpp carried)" % (
                what, kind, held[1])
    int8 = (fmt & FORMAT) == INT8
    if which == WEIGHTS:
        return put((None, held_i, True, latched, int8, active8)), None
    latch = v["latch"]
    if v["lower"] and not two:
        return gs, "vmatmul that keeps its outputs from the upper half on an array of one register (mxu.hpp carried)"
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
    return put((held_w, None, pushed, latched or latch, staged8, staged8 if latch else active8)), None


def declare(g):
    from .. import unitkit
    from ..encoding import encoding
    start, step = unitkit.fifo(_amount, _results, _delay)

    def fifo_step(op, role, state, tok, c):
        # a vpop with `add` takes one result of each of the two arrays it adds (the unpaired clock's FIFO)
        out = step(op, role, state, tok, c)
        v = _view(op, c)
        if role == "pop" and v["add"]:
            out["takes"] = 2
        if v["op"] == _MATMUL:
            # its rows hold its array's input while they enter the line: the array's next vmatmul waits for them
            out["port"], out["interval"] = ("in", v["array"]), _into(op, c)
            # the input queue takes it while the rows before it still enter (the module's text)
            out["ahead"] = max(0, c.key(QUEUE) - _rows(op, c)) // _rows_a_cycle(v["format"], c)
        return out
    # the operand state beside the row FIFOs (unitkit.beside): faults only, no amount
    start, step2 = unitkit.beside(start, fifo_step, _guard_start, _guard)
    # vmatmul, vmatpush, vmatprep: sf.vc.iv 0, 1, 2; vpop: sf.vc.v.i 2 (to_vcix.INSTRUCTIONS)
    encodings = {n: encoding(form, opcode) for (form, opcode), n in _instructions().items()}
    roles = {_PREP: "push", _PUSH: "push", _MATMUL: "push", _POP: "pop"}
    g.declare_unit({
        "name": "mxu",
        "doc": __doc__,
        "machines": ("pytorchsim_tpuv6e", "pytorchsim_tpurdu", "pytorchsim_tpusau"),
        "encodings": tuple(encodings.values()),
        # the dialect's ops, and the same instructions through the generic call (_view reads them alike)
        "ops": {**roles, **{encodings[n]: role for n, role in roles.items()}},
        # the state machine: one FIFO of rows per array and output half (unitkit.fifo); a push's rows are ready the
        # line's delay after it issues
        "resources": lambda c, sizes: _resources(c),
        "start": start,
        "step": step2,
        # a vmatmul the fresh array refuses (no vmatprep held, nothing latched) is taken once they came before it
        "state_faults": True,
    })
