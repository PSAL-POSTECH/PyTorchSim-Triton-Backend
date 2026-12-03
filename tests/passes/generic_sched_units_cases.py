"""The generic unit scheduler's declarations, without a compile: unitkit's building blocks, the registry (the machine's
units, one declaration per encoding), and each unit's state machine walked over abstract ops -- a fault where the C++
model faults or waits for ever, the budget, the pairing, what is left (or forgotten) at the exit.
python3 tests/passes/generic_sched_units_cases.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pytorchsim_triton_compiler.targets.tpu.generic_sched import scheduler, unitkit  # noqa: E402

V6E, RDU = "pytorchsim_tpuv6e", "pytorchsim_tpurdu"
KEYS = {"vpu_num_lanes": 128, "tpu_mxu_queue_entries": 512, "tpu_mxu_delay_cycles": 187, "tpu_mxu_registers": 2,
        "tpu_sfu_latency_cycles": 10, "tpu_sfu_queue_registers": 16, "tpu_xlu_queue_entries": 256,
        "tpu_xlu_latency_cycles": 137, "tpu_xlu_move_latency_cycles": 123, "tpu_xlu_elements_per_cycle": 16,
        "rdu_latency_cycles": 96, "rdu_result_entries": 4}


class Value:
    def __init__(self, regs=1, bits=32, const=None):
        self.regs, self.bits, self.const = regs, bits, const


class Op:
    """An abstract op as a declaration reads it: its name, attributes, and operands (the vl last)."""

    def __init__(self, name, vl=None, regs=1, bits=32, **attrs):
        self.name, self.attributes = name, attrs
        v = Value(regs, bits)
        self.operands = [v, Value(const=vl)]
        self.results = [v]


class Ctx:
    """The machine context a declaration asks (scheduler.Ctx's questions), from KEYS and the abstract ops."""

    def __init__(self, **more):
        self.keys = dict(KEYS, **more)

    @property
    def lanes(self):
        return self.keys["vpu_num_lanes"]

    def key(self, name, default=None):
        if name not in self.keys:
            if default is None:
                raise KeyError(name)
            return default
        return int(self.keys[name])

    def registers(self, v):
        return v.regs

    def register_group(self, v):
        g = 1
        while g < v.regs:
            g *= 2
        return g

    def elem_bits(self, v):
        return v.bits

    def const(self, v):
        return v.const

    def need_const(self, v, what):
        if v.const is None:
            raise ValueError(what)
        return v.const

    def has_attr(self, op, n):
        return n in op.attributes

    def int_attr(self, op, n):
        return int(op.attributes[n])

    def bool_attr(self, op, n):
        return bool(op.attributes[n])

    def str_attr(self, op, n):
        return str(op.attributes[n])


def _declaration(name):
    return scheduler._declaration(name)


def walk(name, ops, c=None):
    """Program order through one declaration: (the first fault or None, the most held per resource, what is held at
    the end, what of it the declaration says is forgotten)."""
    d = _declaration(name)
    c = c or Ctx()
    state = d["start"](c)
    held, most = {}, {}
    for k, op in enumerate(ops):
        role = d["ops"][op.name]
        stp = d["step"](op, role, state, k if role == "push" else None, c)
        if stp.get("fault"):
            return stp["fault"], most, held, {}
        for res, delta in stp.get("delta", {}).items():
            held[res] = held.get(res, 0) + delta
            most[res] = max(most.get(res, 0), held[res])
        state = stp["state"]
    forgotten = d["forgotten"](state, c) if d.get("forgotten") else {}
    return None, most, {k: v for k, v in held.items() if v}, forgotten


# ---- unitkit -----------------------------------------------------------------------------------------------------

def test_stalling_line():
    """g = gcd(queue, every amount) when the line has at least g stages, else 0; nothing for non-integer amounts."""
    assert unitkit.stalling_line(16, 10, [4, 8]) == 4
    assert unitkit.stalling_line(16, 3, [4, 8]) == 0
    assert unitkit.stalling_line(16, 10, [2.5]) == 0
    assert unitkit.stalling_line(16, 10, []) == 0


def test_fifo_pairs_a_pop_with_the_oldest_push():
    start, step = unitkit.fifo(lambda op, role, c: {"r": op if role == "push" else -op},
                               lambda op, c: 1, lambda op, c: 5)
    s = start(None)
    s = step(4, "push", s, "a", None)["state"]
    s = step(4, "push", s, "b", None)["state"]
    got = step(6, "pop", s, None, None)
    assert got["src"] == [("a", "r", 1.0), ("b", "r", 0.5)], got["src"]
    assert got["short"] == 0 and got["delta"] == {"r": -6}


def test_beside_adds_the_guard_fault():
    start, step = unitkit.fifo(lambda op, role, c: {"r": 1 if role == "push" else -1}, lambda op, c: 1,
                               lambda op, c: 0)
    start, step = unitkit.beside(start, step, lambda c: 0, lambda op, role, g, c: (g + 1, "no" if g else None))
    s = start(None)
    first = step(None, "push", s, None, None)
    assert first.get("fault") is None
    assert step(None, "push", first["state"], None, None)["fault"] == "no"


# ---- the registry ------------------------------------------------------------------------------------------------

def test_machine_units():
    """A unit is the machine's because its declaration names the machine's accelerator."""
    assert scheduler.machine_units(V6E) == ["eup", "mxu", "xlu"]
    assert scheduler.machine_units(RDU) == ["eup", "mxu", "rdu"]
    assert scheduler.machine_units("pytorchsim_tpuv3") == []


def test_one_unit_an_encoding():
    """The reduce unit and the cross-lane unit occupy the same encodings: one run cannot declare both."""
    try:
        scheduler.load_units(["xlu", "rdu"])
    except ValueError as e:
        assert "both occupy" in str(e), e
    else:
        raise AssertionError("xlu and rdu were declared together")
    finally:
        scheduler._LOADED[:] = []
    assert scheduler.load_units(["eup", "mxu", "xlu"]) == ["eup", "mxu", "xlu"]
    assert "pytorchsim_tpu.xlu.pop" in scheduler.ROLES
    assert scheduler.load_units(["eup", "mxu", "rdu"]) == ["eup", "mxu", "rdu"]
    assert "pytorchsim_tpu.xlu.pop" in scheduler.ORDERED and "pytorchsim_tpu.xlu.pop" not in scheduler.ROLES


def test_declare_unit_refuses_an_unknown_field():
    try:
        scheduler.declare_unit(dict(_declaration("eup"), name="eup2", encodings=(), ops={}, colour="red"))
    except ValueError as e:
        assert "colour" in str(e), e
    else:
        raise AssertionError("an unknown field was taken")


# ---- the MXU -----------------------------------------------------------------------------------------------------

PREP, PUSH, MATMUL, POP = ("pytorchsim_tpu.mxu.prep", "pytorchsim_tpu.mxu.push", "pytorchsim_tpu.mxu.matmul",
                           "pytorchsim_tpu.mxu.pop")


def _mxu_stream(vl=8, pops=True, array=None, add=False):
    at = {} if array is None else {"array": array}
    ops = [Op(PREP, 1, format=3, input=False, **at), Op(PUSH, 1, format=3, second_half=False, **at),
           Op(PREP, vl, format=3, input=True, **at), Op(MATMUL, vl, format=3, latch=True, **at)]
    if pops:
        more = {"add": True} if add else {}
        ops += [Op(POP, 2 * vl, upper=False, format=0, **dict(at, **more)),
                Op(POP, 2 * vl, upper=True, format=0, **dict(at, **more))]
    return ops


def test_mxu_stream_is_clean():
    why, most, left, _ = walk("mxu", _mxu_stream())
    assert why is None and not left, (why, left)
    assert most == {"lower": 16, "upper": 16}, most


def test_mxu_prep_twice_waits_for_ever():
    ops = _mxu_stream()
    ops.insert(3, Op(PREP, 8, format=3, input=True))
    why = walk("mxu", ops)[0]
    assert why and "still held" in why, why


def test_mxu_pop_missing_is_left_at_the_exit():
    why, _, left, forgotten = walk("mxu", _mxu_stream()[:-1])
    assert why is None and left == {"upper": 16} and not forgotten, (why, left)


def test_mxu_rows_past_the_input_queue():
    why = walk("mxu", _mxu_stream(vl=8), Ctx(tpu_mxu_queue_entries=8))[0]
    assert why and "never enters an input queue" in why, why


def test_mxu_arrays_and_add():
    """Two arrays: each its own resources; a pop with `add` takes from its array and the next."""
    c = Ctx(tpu_mxu_units=2)
    ops = _mxu_stream(array=0, pops=False) + _mxu_stream(array=1, pops=False)
    ops += [Op(POP, 16, upper=h, format=0, array=0, add=True) for h in (False, True)]
    why, most, left, _ = walk("mxu", ops, c)
    assert why is None and not left, (why, left)
    assert set(most) == {"0.lower", "0.upper", "1.lower", "1.upper"}, most
    bad = walk("mxu", [Op(POP, 16, upper=False, format=0, array=1, add=True)], c)[0]
    assert bad and "adds array 2" in bad, bad


def test_mxu_kind_and_int8():
    """A vmatmul of other words than its vmatprep held (int8 against E4M3, both four rows a word); int8 inputs on
    weights that are not."""
    ops = _mxu_stream()
    ops[2], ops[3] = Op(PREP, 8, format=2, input=True), Op(MATMUL, 8, format=1, latch=True)
    why = walk("mxu", ops)[0]
    assert why and "kind" in why, why
    ops[2] = Op(PREP, 8, format=1, input=True)
    why = walk("mxu", ops)[0]
    assert why and "int8 inputs with float weights" in why, why


# ---- the EUP and the XLU -----------------------------------------------------------------------------------------

def test_eup_takes_32_bits_only():
    why = walk("eup", [Op("pytorchsim_tpu.eup.push", 8, regs=1, bits=16)])[0]
    assert why and "16 bits" in why, why


def test_eup_budget_counts_register_groups():
    d = _declaration("eup")
    got = d["resources"](Ctx(), {"registers": [4]})
    assert got == {"registers": (32, 4)}, got     # queues 2 x 16, line gcd(16, 4) = 4 <= 10 stages


def _binds(name, ops, c=None):
    """Each op's bind along `ops` through one declaration (no fault expected)."""
    d, c = _declaration(name), c or Ctx()
    state, out = d["start"](c), []
    for k, op in enumerate(ops):
        role = d["ops"][op.name]
        stp = d["step"](op, role, state, k if role == "push" else None, c)
        assert not stp.get("fault"), stp["fault"]
        out.append(stp.get("bind"))
        state = stp["state"]
    return out


def test_xlu_push_before_a_pop_of_the_result_binds_otherwise():
    """An exchange's result outlives its pops; a later push forgets the slots no pop took. Placed before a pop that
    program order gives the result, the push forgets that pop's slots too and the pop takes the next result's (a wrong
    value: no fault, as many pops): its bind (the slots it forgets) differs from program order's."""
    push = lambda: Op("pytorchsim_tpu.xlu.push", 1, mode="transpose")  # noqa: E731
    pop = lambda: Op("pytorchsim_tpu.xlu.pop", 1)  # noqa: E731
    program = [push(), push(), pop(), pop(), pop(), pop(), push(), push(), pop()]
    placed = [push(), push(), pop(), push(), push(), pop(), pop(), pop(), pop()]
    want, got = _binds("xlu", program)[6], _binds("xlu", placed)[3]
    assert want == (124, False) and got == (127, False), (want, got)


# ---- the spill feedback (pressure) -------------------------------------------------------------------------------

class _PressureCtx:
    def __init__(self):
        self.unit_schedule = {"cap": None, "models": [{"blocks": []}], "registers": 32, "max_group": 8}

    def log(self, s):
        pass


def _with_timing(rows, run):
    """Run `run(pressure)` with gem5's tile timing and llc's spill count stubbed: `rows` yields each timing (a
    list of sample cycles, or an exception to raise); 4 spills and 4 reloads a build."""
    from pytorchsim_triton_compiler.targets.tpu.generic_sched import pressure
    import pytorchsim_triton_compiler.togsim.measure as measure
    rows = iter(rows)

    def tile_rows(ctx):
        got = next(rows)
        if isinstance(got, Exception):
            raise got
        return got
    saved = measure.tile_rows, pressure._spills
    measure.tile_rows, pressure._spills = tile_rows, (lambda ctx: (4, 4))
    try:
        return run(pressure)
    finally:
        measure.tile_rows, pressure._spills = saved


def test_pressure_times_every_build():
    """A build after the retry budget is spent is timed anew: the narrowing it is judged by is its own."""
    def run(p):
        ctx = _PressureCtx()
        p.after_build(ctx, may_step=True)
        p.remember(ctx)
        p.after_build(ctx, may_step=False)
        return p.measure(ctx), p.narrowing_kept(ctx)
    got = _with_timing([[1000], [900]], run)
    assert got == ((900, 8, 1), True), got


def test_pressure_fails_on_a_gem5_failure():
    """gem5 failing (a StageError: a crash, the watchdog's hang) is not a build that cannot be timed."""
    from pytorchsim_triton_compiler.driver.stage import StageError

    def run(p):
        ctx = _PressureCtx()
        p.after_build(ctx)
        try:
            p.measure(ctx)
        except StageError:
            return "raised"
        return "judged on its spills"
    got = _with_timing([StageError("binary", "gem5 exit 86")], run)
    assert got == "raised", got

if __name__ == "__main__":
    failed = 0
    CASES = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for case in CASES:
        try:
            case()
            print("PASS ", case.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL ", case.__name__, "--", type(e).__name__, e)
    sys.exit(1 if failed else 0)
