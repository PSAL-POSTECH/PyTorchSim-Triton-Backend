"""generic_sched: a unit's instruction that gives the core's vector ALU work beside its unit takes the slots the machine
states for it (scheduler.UNIT_OPTIONAL "slots"), and one slot of the issue width when it states none.
    python3 tests/passes/unit_slots_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.contract import target as _target  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import scheduler  # noqa: E402

MISC, PUSHED = "tpu_misc_valu_slots", "tpu_sfu_push_valu_slots"
WORDS = "vector<32xi32>"        # four registers: what the vector ALU takes in a cycle
OPS = {
    "pack": f'%pack = "pytorchsim_tpu.misc.pack"(%w, %w, %n) : ({WORDS}, {WORDS}, i64) -> {WORDS}',
    "unpack_lo": f'%lo = "pytorchsim_tpu.misc.unpack_lo"(%w, %n) : ({WORDS}, i64) -> {WORDS}',
    "unpack_hi": f'%hi = "pytorchsim_tpu.misc.unpack_hi"(%w, %n) : ({WORDS}, i64) -> {WORDS}',
    "unpack_b11": f'%b11 = "pytorchsim_tpu.misc.unpack_b11"(%b) : (vector<32xi8>) -> {WORDS}',
    "minimum": f'%min = "pytorchsim_tpu.misc.minimum"(%w, %w, %n) : ({WORDS}, {WORDS}, i64) -> {WORDS}',
    "maximum": f'%max = "pytorchsim_tpu.misc.maximum"(%w, %w, %n) : ({WORDS}, {WORDS}, i64) -> {WORDS}',
    "lane_idx": f'%lane = "pytorchsim_tpu.misc.lane_idx"(%n) : (i64) -> {WORDS}',
    "push": f'"pytorchsim_tpu.eup.push"(%w) : ({WORDS}) -> ()',
    "pop": f'%pop = "pytorchsim_tpu.eup.pop"() : () -> {WORDS}'}
TAKES = {"pack": MISC, "unpack_lo": MISC, "unpack_hi": MISC, "unpack_b11": MISC, "minimum": MISC, "maximum": MISC,
         "push": PUSHED}


def _scheduled(*lines, **stated):
    """A function of `lines` through the scheduler of a tpuv6e that states `stated` alone of the two keys: the
    scheduler, the function's ops, the cycle its clock issues the last of them in, and the cycles the order counts."""
    subtarget = _target.load("tpuv6e")
    for key in (MISC, PUSHED):
        subtarget.cp.pop(key, None)
    subtarget.cp.update(stated)
    scheduler.load_units(scheduler.machine_units(subtarget.accel))
    report = {"models": []}
    sched = scheduler.Sched(subtarget, report)
    m = ir.Module.parse(f"func.func @f(%w: {WORDS}, %b: vector<32xi8>, %n: i64) {{\n" + "\n".join(lines)
                        + "\nreturn\n}")
    sched.run(m)
    block, = report["models"][0]["blocks"]
    ops = [o.operation for o in m.body.operations[0].regions[0].blocks[0].operations][:-1]
    return sched, ops, int(block["est"]), block["critical"]["virtual_cycles"]


def _issued(**stated):
    """The issue class and the micro-ops of each of OPS."""
    sched, ops, _, _ = _scheduled(*OPS.values(), **stated)
    return {o.name.rsplit(".", 1)[1]: sched.issued_as(o) for o in ops}


def an_instruction_takes_the_slots_the_machine_states():
    """Breaks if an instruction takes the other key's slots or not those of each of its registers, if one no key is of
    takes any, or if a machine without the keys counts otherwise than one slot of the width."""
    assert _issued() == dict.fromkeys(OPS, ("unit", 1)), _issued()
    stated = {MISC: 1, PUSHED: 2}
    got = _issued(**stated)
    assert got == {k: ("valu", 4 * stated[TAKES[k]]) if k in TAKES else ("unit", 1) for k in OPS}, got


def a_conversion_shares_a_cycle_s_slots_with_the_arithmetic():
    """Breaks if the clock, the order or the time of a trip (Sched.span) puts a conversion beside additions, or another
    one, that fill the cycle."""
    three = f"%sum = arith.addi %w, %w : {WORDS}", OPS["pack"], OPS["unpack_lo"]
    assert _scheduled(*three)[2:] == (0, 0)
    sched, ops, clock, cycles = _scheduled(*three, **{MISC: 1})
    assert (clock, cycles, sched.span(ops)) == (2, 2, 3), (clock, cycles, sched.span(ops))


def a_unit_gets_its_instruction_with_the_last_slot():
    """Breaks if a result is there as if the unit had got an instruction whose slots take two cycles in the first."""
    for body, key in (((OPS["push"], OPS["pop"]), PUSHED),
                      ((OPS["pack"], OPS["push"].replace("%w", "%pack"), OPS["pop"]), MISC)):
        within, over = (_scheduled(*body, **{key: k})[2] for k in (1, 2))
        assert over == within + 1, (key, within, over)


CASES = [an_instruction_takes_the_slots_the_machine_states,
         a_conversion_shares_a_cycle_s_slots_with_the_arithmetic,
         a_unit_gets_its_instruction_with_the_last_slot]


def main():
    pytorchsim.register()
    failed = 0
    with ir.Context() as ctx, ir.Location.unknown():
        ctx.allow_unregistered_dialects = False
        for case in CASES:
            try:
                case()
                print(f"PASS  {case.__name__}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:600]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
