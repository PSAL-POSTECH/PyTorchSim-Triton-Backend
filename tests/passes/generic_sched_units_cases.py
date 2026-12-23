"""The generic unit scheduler's declarations, without a compile: unitkit's building blocks, the registry (the machine's
units, one declaration per encoding), and each unit's state machine walked over abstract ops -- a fault where the C++
model faults or waits for ever, the budget, the pairing, what is left (or forgotten) at the exit.
python3 tests/passes/generic_sched_units_cases.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pytorchsim_triton_compiler.targets.tpu.generic_sched import encoding, scheduler, unitkit  # noqa: E402

V6E, RDU = "pytorchsim_tpuv6e", "pytorchsim_tpurdu"
KEYS = {"vpu_num_lanes": 128, "tpu_mxu_queue_entries": 512, "tpu_mxu_delay_cycles": 187, "tpu_mxu_registers": 2,
        "tpu_mxu_units": 1, "tpu_mxu_word_a_cycle": 1, "tpu_mxu_int8_macs_per_pe": 2, "tpu_mxu_fp8_rows_a_cycle": 4,
        "tpu_misc_issue_width": 2,
        "tpu_sfu_latency_cycles": 10, "tpu_sfu_queue_registers": 16, "tpu_xlu_input_entries": 256,
        "tpu_xlu_fold_latency_cycles": 137, "tpu_xlu_move_latency_cycles": 123,
        "tpu_xlu_exchange_32bit_latency_cycles": 123, "tpu_xlu_exchange_16bit_latency_cycles": 97,
        "tpu_xlu_bytes_per_cycle": 1024, "tpu_xlu_output_entries": 392, "tpu_xlu_units": 2,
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

    def field(self, op, n):
        return encoding.decoded(n, op.attributes[n])


def _declaration(name):
    return scheduler._declaration(name)


def _role(d, op):
    """An abstract op's role in declaration `d`: by its name, or by its instruction (encoding.find)."""
    values = encoding.values_of(op.attributes) if op.name.startswith("vcix.") else None
    return encoding.find(d["ops"], op.name, values)


def walk(name, ops, c=None):
    """Program order through one declaration: (the first fault or None, the most held per resource, what is held at
    the end, what of it the declaration says is forgotten)."""
    d = _declaration(name)
    c = c or Ctx()
    state = d["start"](c)
    held, most = {}, {}
    for k, op in enumerate(ops):
        role = _role(d, op)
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
    assert scheduler.machine_units(V6E) == ["dma", "eup", "misc", "mxu", "xlu"]
    assert scheduler.machine_units(RDU) == ["dma", "eup", "misc", "mxu", "rdu"]
    assert scheduler.machine_units("pytorchsim_tpuv3") == ["dma", "misc"]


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
    # the XLU is not declared with the reduce unit: its ops are in no table (opaque, or a clash: scheduler.clash)
    assert "pytorchsim_tpu.xlu.pop" not in scheduler.ROLES and "pytorchsim_tpu.xlu.pop" not in scheduler.PURE
    assert not hasattr(scheduler, "ORDERED")


def _instruction(table, op, **attrs):
    return encoding.find(table, op, encoding.values_of(attrs))


def test_one_form_and_opcode_two_units_by_the_field():
    """sf.vc.v.iv 2 is the special-function unit's vsin .. vatan (field 0..3) and the misc unit's unpack_lo / hi
    (field 8 / 9): the field tells them apart; a field neither model owns is no unit's."""
    scheduler.load_units(["eup", "misc", "mxu", "xlu"])
    try:
        assert _instruction(scheduler.ROLES, "vcix.v.iv", opcode=2, imm=3) == ("eup", "sync", None)
        assert _instruction(scheduler.PURE, "vcix.v.iv", opcode=2, imm=9) == "misc"
        assert _instruction(scheduler.ROLES, "vcix.v.iv", opcode=2, imm=9) is None
        assert _instruction(scheduler.PURE, "vcix.v.iv", opcode=2, imm=5) is None
        assert _instruction(scheduler.ROLES, "vcix.v.iv", opcode=2, imm=5) is None
        # vexp: no field in its mask, any imm; xlu_push by the generic call
        assert _instruction(scheduler.ROLES, "vcix.v.iv", opcode=3, imm=-1) == ("eup", "sync", None)
        assert _instruction(scheduler.ROLES, "vcix.iv", opcode=3, imm=1, rd=0) == ("xlu", "push", None)
    finally:
        scheduler._LOADED[:] = []


def test_declarations_are_the_lowering_table():
    """Every special function and misc op the lowering encodes (to_vcix.SFU_ENCODINGS, MISC_ENCODINGS) is declared
    by its dialect name and by its instruction, with the role and the function the lowering gives it."""
    from pytorchsim_triton_compiler.targets.tpu import to_vcix
    from pytorchsim_triton_compiler.targets.tpu.generic_sched.units import eup
    scheduler.load_units(["eup", "misc", "mxu", "xlu"])
    try:
        for fn, (opcode, imm) in to_vcix.SFU_ENCODINGS.items():
            assert scheduler.ROLES.get(to_vcix.SFU_OP + fn) == ("eup", "sync", None), fn
            assert _instruction(scheduler.ROLES, "vcix.v.iv", opcode=opcode, imm=imm) == ("eup", "sync", None), fn
            assert eup._function(Op("vcix.v.iv", opcode=opcode, imm=imm), Ctx()) == fn
        for name, (form, opcode, imm) in to_vcix.MISC_ENCODINGS.items():
            assert scheduler.PURE.get(to_vcix.MISC_OP + name) == "misc", name
            attrs = {"opcode": opcode} if imm is None else {"opcode": opcode, "imm": imm}
            assert _instruction(scheduler.PURE, form, **attrs) == "misc", name
    finally:
        scheduler._LOADED[:] = []


def test_a_clash_is_the_ops_own_instruction():
    """Which undeclared unit op is a clash (scheduler.clash) is read from the instruction it is: a dialect op's is the
    one convert-to-vcix writes (to_vcix.INSTRUCTIONS). On the reduce unit's machine the XLU is not loaded: its push
    (sf.vc.iv 3) and pop (sf.vc.v.i 1) are the reduce unit's instructions -- clashes -- and its set_pattern and
    push_reduce (sf.vc.ivv 3 / 2), which no loaded unit occupies, are not. A dialect op of a LOADED unit that the
    unit's declaration leaves out is a clash too: its instruction is the unit's."""
    from pytorchsim_triton_compiler.targets.tpu import to_vcix
    scheduler.load_units(scheduler.machine_units(RDU))
    try:
        for name in (to_vcix.XLU_PUSH, to_vcix.XLU_POP):
            why = scheduler.clash(Op(name))
            assert why and "'rdu'" in why and name in why and "no role" in why, (name, why)
        for name in (to_vcix.XLU_SET_PATTERN, to_vcix.XLU_PUSH_REDUCE):
            assert scheduler.clash(Op(name)) is None, name
    finally:
        scheduler._LOADED[:] = []
    scheduler.load_units(["mxu"])
    try:
        del scheduler.ROLES[to_vcix.MXU_PREP]
        why = scheduler.clash(Op(to_vcix.MXU_PREP))
        assert why and "'mxu'" in why and "vcix.iv#2" in why, why
    finally:
        scheduler._LOADED[:] = []


def test_a_declared_dialect_op_is_its_units_instruction():
    """Every unit op convert-to-vcix encodes states its instruction (to_vcix.INSTRUCTIONS), and a declaration that
    names a dialect op whose instruction is not within its encodings is refused."""
    from pytorchsim_triton_compiler.targets.tpu import to_vcix
    assert set(to_vcix.TO_VCIX) == set(to_vcix.INSTRUCTIONS)
    scheduler.load_units([])
    try:
        try:
            scheduler.declare_unit(dict(_declaration("xlu"), ops={to_vcix.MXU_PREP: "push"}))
        except ValueError as e:
            assert "not within its encodings" in str(e), e
        else:
            raise AssertionError("a dialect op of another unit's instruction was declared")
    finally:
        scheduler._LOADED[:] = []


def test_encodings_that_overlap_are_refused():
    """A unit that takes an instruction another loaded unit takes is refused, by field as by opcode."""
    from pytorchsim_triton_compiler.targets.tpu.generic_sched.encoding import encoding as enc
    scheduler.load_units(["eup"])
    try:
        unit = dict(_declaration("misc"), name="misc2", encodings=(enc("vcix.v.iv", 2, imm=(3, 8)),), ops={})
        try:
            scheduler.declare_unit(unit)
        except ValueError as e:
            assert "both occupy" in str(e), e
        else:
            raise AssertionError("an overlapping encoding was taken")
        scheduler.declare_unit(dict(unit, encodings=(enc("vcix.v.iv", 2, imm=(8, 9)),)))
    finally:
        scheduler._LOADED[:] = []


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


def _as_instructions(ops):
    """The MXU stream `ops` (dialect ops) as the generic call states the same instructions (mxu.hpp: sf.vc.iv 0 / 1 /
    2 for vmatmul / vmatpush / vmatprep, the field at 19:15 the format with [2] the inputs' vmatprep or the latch and
    [4:3] the half of the depth, rd the array; sf.vc.v.i 2 for vpop, [2] the upper half, [3] add, rs2 the array)."""
    out = []
    for o in ops:
        a, vl = o.attributes, o.operands[-1].const
        arr = a.get("array", 0)
        if o.name == PREP:
            out.append(Op("vcix.iv", vl, opcode=2, imm=a["format"] | (4 if a["input"] else 0), rd=arr))
        elif o.name == PUSH:
            out.append(Op("vcix.iv", vl, opcode=1, imm=a["format"] | (0x10 if a["second_half"] else 0x08), rd=arr))
        elif o.name == MATMUL:
            out.append(Op("vcix.iv", vl, opcode=0, imm=a["format"] | (4 if a["latch"] else 0), rd=arr))
        else:
            out.append(Op("vcix.v.i", vl, opcode=2, imm=a["format"] | (4 if a["upper"] else 0) | (8 if a.get("add") else 0),
                          rs2=arr))
    return out


def test_mxu_generic_call_is_the_dialects_stream():
    """The MXU's instructions through the generic call are declared (push / pop by Encoding) and walk as the dialect
    ops they are: the clean stream, a vmatprep twice, a pop missing, two arrays with add. A vmatpush whose [4:3]
    names no half of the depth (0, or 3: the v6e's vmatpush3) has no dialect op and is a fault, as in mxu.hpp."""
    d = _declaration("mxu")
    gen = _as_instructions(_mxu_stream())
    assert [_role(d, o) for o in gen] == ["push", "push", "push", "push", "pop", "pop"], [_role(d, o) for o in gen]
    assert walk("mxu", gen) == walk("mxu", _mxu_stream())
    twice = _mxu_stream()
    twice.insert(3, Op(PREP, 8, format=3, input=True))
    why = walk("mxu", _as_instructions(twice))[0]
    assert why and "still held" in why, why
    assert walk("mxu", _as_instructions(_mxu_stream()[:-1]))[:3] == walk("mxu", _mxu_stream()[:-1])[:3]
    c = Ctx(tpu_mxu_units=2)
    two = _mxu_stream(array=0, pops=False) + _mxu_stream(array=1, pops=False)
    two += [Op(POP, 16, upper=h, format=0, array=0, add=True) for h in (False, True)]
    assert walk("mxu", _as_instructions(two), c) == walk("mxu", two, c)
    for half in (0, 0x18):
        bad = _as_instructions(_mxu_stream())
        bad[1] = Op("vcix.iv", 1, opcode=1, imm=encoding.decoded("imm", 3 | half) - (32 if half & 0x10 else 0), rd=0)
        why = walk("mxu", bad)[0]
        assert why and "names no half of the depth" in why, (half, why)


# ---- the EUP and the XLU -----------------------------------------------------------------------------------------

def test_eup_takes_32_bits_only():
    why = walk("eup", [Op("pytorchsim_tpu.eup.push", 8, regs=1, bits=16)])[0]
    assert why and "16 bits" in why, why


EUP_PUSH, EUP_POP = "pytorchsim_tpu.eup.push", "pytorchsim_tpu.eup.pop"


def test_eup_special_waits_on_more_than_a_queue_pushed():
    """A special function shares the EUP's line: with more registers pushed and not popped than the output queue
    holds (16) the line may stop ahead of it, so it is a fault there, and none with 16."""
    vexp = lambda: Op("pytorchsim_tpu.sfu.exp", regs=8)  # noqa: E731
    ok = [Op(EUP_PUSH, 64, regs=8), Op(EUP_PUSH, 64, regs=8), vexp(), Op(EUP_POP, 64, regs=8), Op(EUP_POP, 64, regs=8)]
    assert walk("eup", ok)[0] is None
    over = ok[:2] + [Op(EUP_PUSH, 8, regs=1), vexp()]
    why = walk("eup", over)[0]
    assert why and "17 registers pushed and not popped" in why, why


def test_eup_special_widths_and_timing():
    """16 and 32 bits; 64 for vlog / vatan only (through the generic call, sf.vc.v.iv 2 field 2). Its result is
    ready the line's latency plus its group after issue, and it holds the unit's head for its group."""
    d, c = _declaration("eup"), Ctx()
    start = d["start"](c)
    log64 = Op("vcix.v.iv", regs=2, bits=64, opcode=2, imm=2)
    exp64 = Op("vcix.v.iv", regs=2, bits=64, opcode=3, imm=0)
    assert d["step"](log64, "sync", start, None, c).get("fault") is None
    assert "64 bits" in d["step"](exp64, "sync", start, None, c)["fault"]
    got = d["step"](Op("pytorchsim_tpu.sfu.tanh", regs=4, bits=16), "sync", start, None, c)
    assert got["delay"] == 10 + 4 and got["interval"] == 4 and got["state"] == start and not got.get("fault"), got


def test_misc_is_pure():
    d, c = _declaration("misc"), Ctx()
    got = d["step"](Op("pytorchsim_tpu.misc.pack", 8), "pure", d["start"](c), None, c)
    assert got == {"state": (), "delay": 1, "interval": 0.5}, got


def test_xlu_generic_push_reads_its_field():
    """The generic call's xlu_push (sf.vc.iv 3) carries its operation in the field: imm 1 is a move (replicate
    after), a tile of 64 elements that two pops take whole: XLU 0's output queue holds the 64 slots less the first
    pop's 32 once that pop has closed the tile."""
    push = Op("vcix.iv", 8, opcode=3, imm=1, rd=0)
    pop = Op("vcix.v.i", 32, opcode=1, imm=1, rs2=0)
    why, most, left, _ = walk("xlu", [push] * 8 + [pop, pop])
    assert why is None and not left and most == {"elements": 64, "out0": 32}, (why, most, left)


def test_eup_budget_counts_register_groups():
    d = _declaration("eup")
    got = d["resources"](Ctx(), {"registers": [4]})
    assert got == {"registers": (32, 4)}, got     # queues 2 x 16, line gcd(16, 4) = 4 <= 10 stages


def _binds(name, ops, c=None):
    """Each op's bind along `ops` through one declaration (no fault expected)."""
    d, c = _declaration(name), c or Ctx()
    state, out = d["start"](c), []
    for k, op in enumerate(ops):
        role = _role(d, op)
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
