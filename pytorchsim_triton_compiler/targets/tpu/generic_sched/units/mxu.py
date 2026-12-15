"""Declaration of the matrix unit (tpu::Mxu, Coprocessor examples/tpu/mxu.hpp) for the generic scheduler: data and
small pure functions, no scheduler code. The form is scheduler.UNIT_FIELDS.

The model: tpu_mxu_units arrays (1 when unsaid), each an input queue -> a delay line -> one output queue per half of
its columns ("lower", and "upper" when an operand spans two registers, tpu_mxu_registers 2). A vmatmul puts its rows
in its array's input queue (carry_out: it waits while input.available() < rows); a finished word leaves the line only
when EVERY output queue of the array has room for its rows (Array::flow); a vpop takes vl rows of one half of its
array, and a vpop with [3] (the op's `add`) also vl rows of the same half of the next array (the v6e's vpop.add).
The queues are tpu_mxu_queue_entries rows each (Array::configure). An op names its array by its `array` attribute
(rd[3:0], a vpop's rs2; absent: array 0).

State machine: one FIFO of rows per (array, half) (unitkit.fifo), and beside it (unitkit.beside) each array's operand
state -- the vmatprep each operand holds (its rows and the kind of its words), whether weights were pushed and
latched and whether they are int8 -- whose only effect is the faults of _guard (mxu.hpp carried())."""

QUEUE, DELAY, REGISTERS, ARRAYS = "tpu_mxu_queue_entries", "tpu_mxu_delay_cycles", "tpu_mxu_registers", "tpu_mxu_units"
FORMAT, INT8, E5M2 = 0x3, 1, 0x10       # mxu.hpp FORMAT, INT8; to_vcix.E5M2_RD carried in the op's format
ARRAY_ATTR, ADD_ATTR = "array", "add"   # lower_matmul.ARRAY_ATTR, ADD_ATTR

_PREP, _PUSH = "pytorchsim_tpu.mxu.prep", "pytorchsim_tpu.mxu.push"
_MATMUL, _POP = "pytorchsim_tpu.mxu.matmul", "pytorchsim_tpu.mxu.pop"
WEIGHTS, INPUTS = 0, 1


def _arrays(c):
    return c.key(ARRAYS, 1)


def _halves(c):
    return ("lower", "upper") if c.key(REGISTERS) > 1 else ("lower",)


def _res(c, array, half):
    """A resource's name: the half alone on a machine of one array (as the reports had it), else `<array>.<half>`."""
    return half if _arrays(c) == 1 else "%d.%s" % (array, half)


def _array(op, c):
    return c.int_attr(op, ARRAY_ATTR) if c.has_attr(op, ARRAY_ATTR) else 0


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
    return c.need_const(op.operands[-1], "the vl of %s" % op.name) * _rows_in_word(c.int_attr(op, "format"))


def _amount(op, role, c):
    a = _array(op, c)
    if role == "push":
        # a matmul's rows go through its array's input queue and line into EVERY output queue of the array (a word
        # leaves the line only when every output queue has room for its rows); a prep / a weight push stages an
        # operand and puts nothing in the queues
        rows = _rows(op, c) if op.name == _MATMUL else 0
        return {_res(c, a, h): rows for h in _halves(c)}
    # a pop takes its vl rows from one half of its array, and with `add` as many from that half of the next array
    half = "upper" if c.bool_attr(op, "upper") else "lower"
    vl = c.need_const(op.operands[-1], "the vl of a pop")
    out = {_res(c, a, half): -vl}
    if c.has_attr(op, ADD_ATTR):
        out[_res(c, a + 1, half)] = -vl
    return out


def _results(op, c):
    """Pops a matmul's results feed where the code does not pair them: each half hands its rows out a register
    (vl rows) a pop, as the lowering pops them -- rows / vl pops a half."""
    return len(_halves(c)) * _rows_in_word(c.int_attr(op, "format"))


def _delay(op, c):
    """The array's line: tpu_mxu_delay_cycles, unsaid the model's width + depth - 1 stages (configure)."""
    return c.key(DELAY, 2 * c.key(REGISTERS) * c.lanes - 1)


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
      - a vmatprep on an array of one register;
      - a vmatpush of the second half of the depth on an array of one register;
      - on an array of two registers, a vmatpush / vmatmul with no vmatprep of its operand held, or of other rows
        or another kind of words than the vmatprep held;
      - a vmatmul that latches with no vmatpush ever before it, or one that does not latch with no latch ever before
        it; one whose inputs are int8 and its weights not, or the other way;
      - a vmatmul of more rows than the input queue holds: it waits for room for all of them (carry_out:
        a.input.available() < rows) -- a hang. (Its sibling for capacity, held rows past the queues, is the
        "resources" budget.)
    The SEW checks of carried() are not stated (the compiler writes words of 32 bits), nor the pop's format against
    the rows it takes (a value check, not an order one)."""
    a = _array(op, c)
    n = _arrays(c)
    if a >= n:
        return gs, "%s of array %d, and the machine has %d (%s)" % (op.name, a, n, ARRAYS)
    if role != "push":
        if c.has_attr(op, ADD_ATTR) and a + 1 >= n:
            return gs, "vpop that adds array %d's rows, and the machine has %d (%s)" % (a + 1, n, ARRAYS)
        return gs, None
    held_w, held_i, pushed, latched, staged8, active8 = gs[a]
    two = c.key(REGISTERS) > 1
    fmt = c.int_attr(op, "format")
    vl = c.const(op.operands[-1])
    rows = vl * _rows_in_word(fmt) if vl is not None else "?"
    kind = _kind(fmt)

    def put(state):
        return gs[:a] + (state,) + gs[a + 1:]
    if op.name == _PREP:
        which = INPUTS if c.bool_attr(op, "input") else WEIGHTS
        if (held_i if which == INPUTS else held_w) is not None:
            return gs, ("vmatprep of the %s while the vmatprep before it is still held: it waits for a vmatpush / "
                        "vmatmul behind it, for ever (mxu.hpp carried)" % ("inputs" if which else "weights"))
        if not two:
            return gs, "vmatprep on an array of one register: no upper half (mxu.hpp carried)"
        got = (rows, kind)
        return put((held_w, got, pushed, latched, staged8, active8) if which == INPUTS
                   else (got, held_i, pushed, latched, staged8, active8)), None
    which = WEIGHTS if op.name == _PUSH else INPUTS
    held = held_w if which == WEIGHTS else held_i
    what = "vmatpush" if which == WEIGHTS else "vmatmul"
    if which == WEIGHTS and c.bool_attr(op, "second_half") and not two:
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
    latch = c.bool_attr(op, "latch")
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
        if role == "pop" and c.has_attr(op, ADD_ATTR):
            out["takes"] = 2
        return out
    # the operand state beside the row FIFOs (unitkit.beside): faults only, no amount
    start, step2 = unitkit.beside(start, fifo_step, _guard_start, _guard)
    g.declare_unit({
        "name": "mxu",
        "doc": __doc__,
        "machines": ("pytorchsim_tpuv6e", "pytorchsim_tpurdu"),
        # vmatmul, vmatpush, vmatprep: sf.vc.iv 0, 1, 2; vpop: sf.vc.v.i 2 (to_vcix._mxu / _mxu_pop)
        "encodings": (encoding("vcix.iv", 0), encoding("vcix.iv", 1), encoding("vcix.iv", 2), encoding("vcix.v.i", 2)),
        "ops": {
            _PREP: "push",
            _PUSH: "push",
            _MATMUL: "push",
            _POP: "pop",
        },
        # the state machine: one FIFO of rows per array and output half (unitkit.fifo); a push's rows are ready the
        # line's delay after it issues
        "resources": lambda c, sizes: _resources(c),
        "start": start,
        "step": step2,
        # a vmatmul the fresh array refuses (no vmatprep held, nothing latched) is taken once they came before it
        "state_faults": True,
    })
