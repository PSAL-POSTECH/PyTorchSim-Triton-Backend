"""generic_sched: a unit's instruction that gives the core's vector ALU work beside its unit takes the slots its unit
declares for it (scheduler.UNIT_OPTIONAL "slots"), one for each of its registers.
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

WORDS = "vector<32xi32>"        # four registers: what the vector ALU takes in a cycle
ARITHMETIC = {
    "pack": f'%pack = "pytorchsim_tpu.misc.pack"(%w, %w, %n) : ({WORDS}, {WORDS}, i64) -> {WORDS}',
    "unpack_lo": f'%lo = "pytorchsim_tpu.misc.unpack_lo"(%w, %n) : ({WORDS}, i64) -> {WORDS}',
    "unpack_hi": f'%hi = "pytorchsim_tpu.misc.unpack_hi"(%w, %n) : ({WORDS}, i64) -> {WORDS}',
    "unpack_b11": f'%b11 = "pytorchsim_tpu.misc.unpack_b11"(%b) : (vector<32xi8>) -> {WORDS}',
    "minimum": f'%min = "pytorchsim_tpu.misc.minimum"(%w, %w, %n) : ({WORDS}, {WORDS}, i64) -> {WORDS}',
    "maximum": f'%max = "pytorchsim_tpu.misc.maximum"(%w, %w, %n) : ({WORDS}, {WORDS}, i64) -> {WORDS}',
    "lane_idx": f'%lane = "pytorchsim_tpu.misc.lane_idx"(%n) : (i64) -> {WORDS}',
    "push": f'"pytorchsim_tpu.eup.push"(%w) : ({WORDS}) -> ()'}
POP = f'%pop = "pytorchsim_tpu.eup.pop"() : () -> {WORDS}'


def _scheduled(*lines, **gem5):
    """A function of `lines` through the scheduler of a tpuv6e, `gem5` stated beside its core's keys: the scheduler, the
    function's ops, the cycle its clock issues the last of them in, the cycles the order counts, and the module, which
    the ops live in."""
    subtarget = _target.load("tpuv6e")
    subtarget.gem5.update(gem5)
    scheduler.load_units(scheduler.machine_units(subtarget.accel))
    report = {"models": []}
    sched = scheduler.Sched(subtarget, report)
    m = ir.Module.parse(f"func.func @f(%w: {WORDS}, %b: vector<32xi8>, %n: i64) {{\n" + "\n".join(lines)
                        + "\nreturn\n}")
    sched.run(m)
    block, = report["models"][0]["blocks"]
    ops = [o.operation for o in m.body.operations[0].regions[0].blocks[0].operations][:-1]
    return sched, ops, int(block["est"]), block["critical"]["virtual_cycles"], m


def an_instruction_takes_the_slots_its_unit_declares():
    """Breaks if one that takes the arithmetic's slots takes none, or not one for each of its registers, or if a pop
    takes any."""
    sched, ops, *_kept = _scheduled(*ARITHMETIC.values(), POP)
    got = {o.name.rsplit(".", 1)[1]: sched.issued_as(o) for o in ops}
    assert got == {**dict.fromkeys(ARITHMETIC, ("valu", 4)), "pop": ("unit", 1)}, got


def all_units_share_the_slots_of_their_results():
    """Breaks if a unit's result takes no slot of those the machine has for all units' or not one a register."""
    for a_cycle, cycles in ((4, 1), (2, 2), (1, 4)):
        sched, ops, *_kept = _scheduled(ARITHMETIC["push"], POP, vpu_pop_slots=a_cycle)
        (key, most, taken), = [h for h in sched.held_rates("eup", sched.alone(ops[1], scheduler.role_of(ops[1])))
                               if h[0][0] == "slots"]
        assert (key, taken / most) == (("slots", "pop"), cycles), (key, most, taken)


def a_conversion_shares_a_cycle_s_slots_with_the_arithmetic():
    """Breaks if the clock or the order puts a conversion beside additions, or another one, that fill the cycle."""
    three = f"%sum = arith.addi %w, %w : {WORDS}", ARITHMETIC["pack"], ARITHMETIC["unpack_lo"]
    _, _, clock, cycles, _ = _scheduled(*three)
    assert (clock, cycles) == (2, 2), (clock, cycles)


CASES = [an_instruction_takes_the_slots_its_unit_declares,
         all_units_share_the_slots_of_their_results,
         a_conversion_shares_a_cycle_s_slots_with_the_arithmetic]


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
