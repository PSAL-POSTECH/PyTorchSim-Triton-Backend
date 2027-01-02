"""order_allocated on llc's machine IR behind its vectors' registers, a few instructions at a time: their order, the
registers they then have, and the spilled vectors laid out. Whether a text still does its work is order_check's to say,
which knows nothing of the pass, and whether llc takes it, llc's own verifier's.
    python3 tests/passes/order_allocated_cases.py        exit 0 iff every case holds"""
import os
import re
import subprocess
import sys
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from pytorchsim_triton_compiler.contract import target  # noqa: E402
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402
from pytorchsim_triton_compiler.pipeline.codegen.riscv import order_allocated  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import allocated_units  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import scheduler  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched.encoding import encoding  # noqa: E402
from runtime import order_check  # noqa: E402
from runtime.mir_text import (CALL, CFG, HALF, STATE, WAIT, add, exchange, exchanged, exp, exp_result,  # noqa: E402
                              group, lane_index, load, matmul, multiply_add, prep, product, reload, spill, splat,
                              store, tanh, text, weights, work)

V6E = target.load("tpuv6e")             # the cases are about its core and its units
V3 = target.load("tpuv3")               # its vector instruction waits a cycle for a vsetvli
ARGUMENTS = ["%1:gpr = COPY $x10", "%2:gpr = COPY $x11"]
LENGTH = CFG.replace("-1 /* vl=VLMAX */", "%3 /* vl */")
LATE = [load(8), add(10, 8, 8)]         # the sum waits for the load, and the core for the sum
KEPT = [store(10), store(12, 64), "PseudoRET"]


def _early(cfg=CFG):
    """What the core has to wait for nothing for, one after the other."""
    return [splat(12, cfg=cfg), work("SUB", 12, 12, 12, cfg=cfg), work("XOR", 12, 12, 12, cfg=cfg)]


def _ordered(mir, machine=V6E):
    """`mir` as the pass leaves it, which must do the same work."""
    out = order_allocated.order(mir, machine)
    found = order_check.differences(mir, out, machine)
    if found:
        raise AssertionError("\n".join(map(str, found)) + "\n" + out)
    return out


def _block(*lines, entered=(), **more):
    """`lines` as the pass leaves them, the registers `entered` written before them."""
    return _ordered(text(([*ARGUMENTS, *lines], (), *entered)), **more)


def _is_before(out, first, second):
    return out.index(first) < out.index(second)


def _registers(out, op):
    """The vector registers of the first instruction with `op` in its name, the first of each group."""
    line = next(i for i in out.partition("body:")[2].splitlines() if op in i)
    return [int(r) for r in re.findall(r"\$v(\d+)", line)]


def _compiled(mir):
    """What llc compiles `mir` to from where the pass leaves it, its verifier with nothing to say, or None."""
    ran = subprocess.run([toolchain.LLC, "-x=mir", f"-march={V6E.llc_march()}", f"-mattr={V6E.llc_mattr()}",
                          f"--riscv-v-vector-bits-max={V6E.vlen_bits}", "-verify-machineinstrs",
                          f"-start-before={order_allocated.PASS}"], input=mir, capture_output=True, text=True)
    print(ran.stderr, end="")
    return None if ran.returncode else ran.stdout


def _frame(mir):
    """The registers of each stack object `mir` lists, by its number."""
    return {int(n): int(size) // 8 for n, size in re.findall(r"^  - \{ id: (\d+), .*?size: (\d+),", mir, re.M)}


def a_length_two_instructions_read_is_set_once():
    """Breaks if llc, gone on from the text, no longer knows that a register still holds the same length."""
    out = _block("%3:gprnox0 = ADDI $x0, 24", load(8), add(10, 8, 8, LENGTH), add(10, 10, 8, LENGTH), store(10),
                 "PseudoRET")
    return _compiled(out).count("vsetvli") == 1


def an_instruction_passes_a_change_of_configuration():
    """Breaks if two instructions of different vector configurations keep their order for that alone."""
    out = _block(*LATE, *_early(HALF), *KEPT)
    return _is_before(out, "VMV_V_I", "VADD") and _compiled(out)


def the_configuration_in_force_goes_first():
    """Breaks if the core stops for a change of configuration with work of the one in force left."""
    out = _block(*(splat(8 + n, 1, (CFG, HALF)[n % 2]) for n in range(4)), "PseudoRET", machine=V3)
    return re.findall(r"\$v\d+ = .*(e\d+)", out) == ["e32"] * 2 + ["e16"] * 2


def an_instruction_starts_when_all_its_registers_are_ready():
    """Breaks if one whose first register is ready goes before others that could, and holds them back for its second."""
    out = _block(load(14), load(8, 64, 1), load(9, 96, 1), work("SUB", 10, 8, 8),
                 *[work("XOR", 16 + 2 * n, 14, 14) for n in range(7)], "PseudoRET")
    return _is_before(out, "VXOR", "VSUB")


def a_store_the_scratchpad_has_no_port_for_lets_others_go():
    """Breaks if more stores are taken to start in a cycle than it serves: what could start with them then waits."""
    out = _block(splat(8, 4), WAIT, *[store(8 + n, 32 * n, registers=1) for n in range(3)], splat(16),
                 *[work("XOR", 16, 16, 16)] * 6, store(16, 512), "PseudoRET")
    return out[:out.rindex("VMV_V_I")].count("VS1R_V") < 3


def an_integer_is_used_in_the_cycle_it_is_made_in():
    """Breaks if an integer that needs no more than one made in its cycle is made behind a load that waits for that."""
    out = _block("%3:gpr = XORI %1, 8", load(8, 0, 1).replace("%1", "%3"), "%4:gpr = XORI %3, 8",
                 load(9, 32, 1).replace("%1", "%4"), work("ADD", 10, 8, 9, 1), store(10, registers=1), "PseudoRET")
    return _is_before(out, "%4:gpr", "VL1RE32_V %3")


def a_result_takes_a_free_group_where_older_work_needs_its_own():
    """Breaks if an instruction waits for no more than the register llc gave its result."""
    out = _block(*LATE, splat(8), work("SUB", 12, 8, 8), work("XOR", 12, 12, 12), *KEPT)
    new = _registers(out, "VMV_V_I")[0]
    return (_is_before(out, "VMV_V_I", "VADD") and new != 8 and _registers(out, "VSUB")[2:] == [new, new]
            and _compiled(out))


def a_result_waits_where_no_group_is_free():
    """Breaks if a value is written over one that is still to be read."""
    out = _block(load(16, 256, 8), load(24, 512, 8), load(8, 0, 8), store(8, 0, registers=8), splat(8, 8),
                 store(8, 256, registers=8), WAIT, store(16, 512, registers=8), store(24, 768, registers=8),
                 "PseudoRET")
    return _is_before(out, "into @b + 0", "VMV_V_I") and _registers(out, "VMV_V_I")[0] == 8


def a_result_read_in_place_keeps_its_register():
    """Breaks if an operand whose content counts is torn from the result the instruction ties it to."""
    out = _block(splat(8), splat(12), load(14), add(10, 14, 8), multiply_add(8, 12, 12), work("XOR", 12, 8, 8), *KEPT)
    return _registers(out, "VMACC")[:2] == [8, 8] and _is_before(out, "VADD", "VMACC") and _compiled(out)


def an_undefined_operand_tied_to_the_result_is_renamed_with_it():
    """Breaks if a result has another register than the operand the instruction ties to it."""
    out = _block(*LATE, splat(8), work("SUB", 8, 8, 8), work("XOR", 12, 8, 8), *KEPT)
    tied = [_registers(out, op)[:2] for op in ("VMV_V_I", "VSUB")]
    return all(a == b != 8 for a, b in tied) and _compiled(out)


def _with_no_others_free(*lines, free=()):
    """`lines` where every register but v0, v1 and `free` holds what is read behind them."""
    held = [(n, 1) for n in range(2, 8) if n not in free] + [(8, 8), (16, 8), (24, 8)]
    return _block(*(load(n, 32 * n, size) for n, size in held), WAIT, *lines, WAIT,
                  *(store(n, 32 * n, registers=size) for n, size in held), "PseudoRET")


def the_mask_register_is_never_given():
    """Breaks if v0 is given to a value that is no mask because nothing else is free."""
    out = _with_no_others_free(load(1, 0, 1), store(1, 0, registers=1), splat(1, 1), store(1, 32, registers=1))
    return _registers(out, "VMV_V_I") == [1, 1]


def a_group_starts_at_a_multiple_of_its_size():
    """Breaks if two free registers are given that no instruction can name as one group."""
    out = _with_no_others_free(load(2), store(2), splat(2), *[work("XOR", 2, 2, 2)] * 4, store(2, 64),
                               free=(2, 3, 5, 6))
    return _registers(out, "VMV_V_I") == [2, 2]


def a_register_read_behind_the_run_keeps_its_name():
    """Breaks if a value is renamed that something reads behind a wait, in the next block, or in the loop's next trip.
    """
    run = [load(10), add(12, 10, 8), splat(8), work("SUB", 14, 8, 8), store(12), store(14, 64)]
    before = [*ARGUMENTS, load(8)]
    outs = (_ordered(text(([*before, *run, WAIT, store(8, 128), "PseudoRET"], ()))),
            _ordered(text(([*before, *run], (1,)), ([store(8, 128), "PseudoRET"], (), group(8)))),
            _ordered(text((before, (1,)), ([store(8, 128), *run, "BNE %5, $x0, %bb.1"], (1, 2), group(8)),
                          (["PseudoRET"], ()))))
    return all(_registers(out, "VMV_V_I")[0] == 8 for out in outs)


def two_results_read_as_one_group_move_together():
    """Breaks if the halves of a group are renamed apart, or if both wait for the registers llc gave them."""
    out = _block(*LATE, splat(8, 1), splat(9, 1), work("SUB", 12, 8, 8), work("XOR", 12, 12, 12), *KEPT)
    first, new = _registers(out, "VMV_V_I")[0], _registers(out, "VSUB")[2]
    return new != 8 and first in (new, new + 1) and _is_before(out, "VSUB", "VADD") and _compiled(out)


def what_is_made_in_place_moves_with_what_was_there():
    """Breaks if an instruction that writes over its own operand waits for older work that needs the register."""
    out = _block(*LATE, splat(14), splat(8), multiply_add(8, 14, 14), work("XOR", 12, 8, 8), *KEPT)
    new = _registers(out, "VMACC")
    return new[0] == new[1] != 8 and _is_before(out, "VMACC", "VADD") and _compiled(out)


def half_a_group_waits_for_the_readers_of_what_it_is_written_over():
    """Breaks if, of what shares a group, the younger goes first with the group in other registers."""
    halves = [work("AND", 8, 14, 14, 1), work("OR", 9, 14, 14, 1)]
    out = _block(load(14, 128), *LATE, *halves, work("SUB", 12, 8, 8), splat(8, 1), work("XOR", 12, 8, 12), *KEPT)
    return _is_before(out, "VSUB", "VMV_V_I")


def half_a_group_stays_with_the_half_that_is_placed():
    """Breaks if a half goes to other registers with one that is in its place, over what has stood there since."""
    out = _block(splat(9, 1), load(14), work("ADD", 10, 14, 15, 1), work("SUB", 11, 10, 10, 1),
                 work("XOR", 11, 11, 11, 1), work("AND", 12, 11, 9, 1), splat(8, 1), load(2, 128), store(2, 128),
                 work("OR", 9, 10, 14, 1), work("SUB", 16, 8, 8), store(12, registers=1), store(16, 64), "PseudoRET")
    return _is_before(out, "VAND", "VOR")


def what_goes_with_a_value_from_before_a_wait_keeps_its_register():
    """Breaks if a half is renamed though the other half is from before the wait, or a sum written over such a value."""
    def behind_it(*lines):
        return _block(load(8), WAIT, load(10), add(12, 10, 8), *lines, work("SUB", 14, 8, 8),
                      *[work("XOR", 14, 14, 14)] * 4, store(12), store(14, 64), "PseudoRET")
    half, sum_ = behind_it(splat(9, 1)), behind_it(splat(14), multiply_add(8, 14, 14))
    return _registers(half, "VMV_V_I") == [9, 9] and _registers(sum_, "VMACC")[:2] == [8, 8]


def a_result_never_overlaps_its_sources():
    """Breaks if a result is given the registers its own instruction is the last to read."""
    gather = ("early-clobber renamable $v8m8 = PseudoVRGATHER_VV_M8_E32 undef renamable $v8m8, renamable $v16m8, "
              f"renamable $v24m8, {CFG}, 1 /* ta, mu */")
    out = _block(load(16, 256, 8), load(24, 512, 8), load(8, 0, 8), store(8, 0, registers=8), gather,
                 store(8, 256, registers=8), "PseudoRET")
    return _registers(out, "VRGATHER") == [8, 8, 16, 24]


def a_register_without_the_renamable_flag_keeps_its_name():
    """Breaks if a register is changed that llc says has to be the one it is, or the other half of its group is."""
    whole, halves = [splat(8).replace("renamable ", "", 1)], [splat(8, 1), splat(9, 1).replace("renamable ", "", 1)]
    return all(_registers(_block(*LATE, *made, work("SUB", 12, 8, 8), *KEPT), "VMV_V_I")[0] == 8
               for made in (whole, halves))


def a_tuple_of_registers_keeps_its_name():
    """Breaks if two registers that are no group, as a segment load's, become one: llc has no copy between the two."""
    pair = "renamable $v13_v14 = COPY renamable $v21_v22"
    out = _block(load(8), add(10, 8, 14), pair, work("SUB", 12, 13, 14, 1), work("XOR", 12, 12, 12, 1), store(10),
                 store(12, 64, registers=1), "PseudoRET", entered=(group(14), "$v21", "$v22"))
    return "$v13_v14 = COPY" in out


def nothing_passes_a_transfer_a_wait_a_mark_or_a_call():
    """Breaks if work moves into another tile, or reads a buffer before it is filled."""
    kinds = {"transfer": WAIT.replace("0x41, x0, x0, x0", "0x40, x0, $0, $1"), "wait": WAIT,
             "mark": WAIT.replace("CUSTOM_3, 0, 0x41", "CUSTOM_3, 0, 0x43"), "call": CALL}
    return all(_is_before(_block(*LATE, store(10), i, *_early(), *KEPT[1:]), "VADD", "VMV_V_I")
               for i in kinds.values())


def a_mask_load_ends_no_run():
    """Breaks if the work behind a load of a mask waits for the work before it."""
    mask = f"renamable $v0 = PseudoVLM_V_B16 undef renamable $v0, %1, {CFG[:-11]}, 0 /* e8 */, 2 /* tu, ma */ :: " \
           "(load (s16) from @a + 128, addrspace 1)"
    return _is_before(_block(*LATE, mask, *_early(), *KEPT), "VMV_V_I", "VADD")


def a_load_waits_only_for_stores_of_its_bytes():
    """Breaks if a load passes a store into what it reads, or waits for one of other bytes, a masked store's, which
    says no size, reach no further than its registers."""
    masked = (f"PseudoVSE32_V_M2_MASK renamable $v10m2, %1, $v0, {CFG} :: (store unknown-size into @a + 128, "
              "addrspace 1)")

    def passes(by, at):
        out = _block(*LATE, by, load(12, at), work("SUB", 12, 12, 12), work("XOR", 12, 12, 12), *KEPT,
                     entered=("$v0",))
        return _is_before(out, f"from @a + {at}", "into @a + 128")
    return [passes(by, at) for by in (store(10, 128, "@a", "%1"), masked) for at in (96, 160, 64, 192)] == [
        False, False, True, True] * 2


def an_object_not_said_meets_every_other():
    """Breaks if a store through a pointer nothing is known of is passed by a load."""
    unsaid = store(10).partition(" :: ")[0] + " :: (store (<vscale x 1 x s128>) into %ir.p, align 4)"
    out = _block(*LATE, unsaid, load(12, 64), work("SUB", 12, 12, 12), work("XOR", 12, 12, 12), *KEPT)
    return _is_before(out, unsaid.partition(" ")[0], "from @a + 64")


def a_scalar_written_twice_keeps_its_order():
    """Breaks if an address is moved on before all have read it, or if what reads a scalar finds the value before the
    last."""
    moved = ["%2:gpr = ADDI %2, 64", store(12), work("SUB", 14, 12, 12), work("XOR", 14, 14, 14), store(14, 64)]
    twice = ["%3:gpr = PseudoVMV_X_S renamable $v10, 5 /* e32 */", "%3:gpr = ADDI %1, 64",
             load(14).replace("%1", "%3"), *_early(), store(14, 128)]
    return (_is_before(_block(splat(12), *LATE, store(10), *moved, "PseudoRET"), "into @b", "ADDI")
            and _is_before(_block(*LATE, *twice, *KEPT), "VMV_X_S", "ADDI"))


def a_pure_units_instruction_is_no_pop():
    """Breaks if an instruction that is its operands' alone waits for the work before it, as one that takes a unit's
    result, whether or not its text names the units' state."""
    def passes(number):
        out = _block(*LATE, number, *(work(op, 12, 12, 12) for op in ("SUB", "XOR")), *KEPT)
        return _is_before(out, "SF_VC", "VADD")
    return passes(lane_index(12)) and passes(lane_index(12).replace("_M2", "_SE_M2") + ", " + STATE)


def a_units_instruction_takes_the_slots_its_unit_states():
    """Breaks if one that gives the vector ALUs work beside its unit is issued as if it gave them none."""
    allocated_units.facts("", V6E)
    lines = [load(14), lane_index(10), *map(splat, (12, 16, 18, 20)), load(8, 64, 1), store(8, registers=1),
             "PseudoRET"]
    with mock.patch.dict(scheduler.UNITS["misc"], slots={}):
        none = _block(*lines)
    last = f"renamable {group(20)} = PseudoVMV_V_I"
    return _is_before(_block(*lines), "VL1RE32", last) and _is_before(none, last, "VL1RE32")


def two_units_pass_each_other():
    """Breaks if an instruction waits for another unit's."""
    return _is_before(_block(load(8), weights(8), splat(12), exp(12), "PseudoRET"), "SF_VC_VV", "SF_VC_IV")


def a_unit_keeps_its_own_order():
    """Breaks if a unit is told something before what it was told first."""
    out = _block(load(8), weights(8), splat(12), weights(12), "PseudoRET")
    return [int(r) for r in re.findall(r"SF_VC_IV\w+ 1, 0, renamable \$v(\d+)", out)] == [8, 12]


def an_instruction_no_unit_declares_keeps_its_order_with_all():
    """Breaks if one passes another whose unit the machine does not declare: it may be the same."""
    return order_allocated.applies(V3) and _is_before(
        _block(load(8), weights(8), splat(12), exp(12), "PseudoRET", machine=V3), "SF_VC_IV", "SF_VC_VV")


def _pop_stays_first(*lines):
    """Whether a pop the core waits long for stays in front of `lines`, which need nothing of it, as what needs it
    comes behind them all."""
    out = _block(splat(8), exchange(8), exchanged(10), *lines, *[add(10, 10, 10)] * 4, WAIT, "PseudoRET")
    return _is_before(out, "SF_VC_V_I", "PseudoVSUB")


def no_more_waits_behind_a_pop_than_the_alus_have_stages():
    """Breaks if arithmetic ends before the pop in front of it: until that ends, a vector ALU holds it, and what comes
    behind waits for those."""
    return _pop_stays_first(*_sums(4)) and not _pop_stays_first(*_sums(8))


def a_pop_goes_when_its_unit_has_its_result():
    """Breaks if the core stops for a result still on its way with other work left, or leaves one that is there behind
    work that waits."""
    pushed, pop = [splat(8), splat(14), exp(8)], [exp_result(12), *[work("XOR", 12, 12, 12)] * 4]
    others, late = [splat(10), *[work("AND", 10, 10, 10)] * 5], [work("SUB", 14, 14, 14)] * 16 + [WAIT]
    return (_is_before(_block(*pushed, *pop, *others, *KEPT), f"{group(10)} = PseudoVMV", "SF_VC_V_X")
            and _is_before(_block(*pushed, *late, *LATE, *pop, *KEPT), "SF_VC_V_X", "VADD"))


def a_pop_stays_behind_the_work_in_front_of_it():
    """Breaks if the core stops for a result it does not know the time of with other work left: nothing is known of the
    push, it is in another block, or its length is in a register."""
    late, then = [load(8), weights(8), splat(10)], [work("SUB", 12, 12, 12), work("XOR", 12, 12, 12), *KEPT]
    behind = _ordered(text(([*ARGUMENTS, splat(8), exp(8)], (1,)), ([*LATE, exp_result(12), *then], ())))
    told = ["%3:gprnox0 = ADDI $x0, 16", splat(8), prep(8), weights(8), prep(8, inputs=True), matmul(8, cfg=LENGTH)]
    return (_is_before(_block(*LATE, exp_result(12), *then), "VADD", "SF_VC_V_X")
            and _is_before(_block(*late, exp_result(12), *then), "SF_VC_IV", "SF_VC_V_X")
            and _is_before(behind, "VADD", "SF_VC_V_X")
            and _is_before(_block(*told, *LATE, product(12), *then), "VADD", "SF_VC_V_I"))


def a_push_and_a_pop_pass_each_other():
    """Breaks if a unit is told nothing more while a result is on its way, though it takes what it is told in the order
    it comes, or if one that is there waits for what the unit is told next."""
    pushed, late = [splat(8), splat(14), exp(8)], [work("SUB", 14, 14, 14)] * 16 + [WAIT]
    ahead = _block(*pushed, exp_result(10), exp(14), exp_result(12), *KEPT)
    there = _block(*pushed, *late, *LATE, exp(10), exp_result(12), work("XOR", 12, 12, 12), *KEPT[:2], WAIT,
                   exp_result(14), store(14, 128), "PseudoRET")
    first, second = ([prep(8, a), weights(8, a), prep(8, a, inputs=True), matmul(8, a)] for a in (0, 1))
    arrays = _block(splat(8), *first, product(10), *second, *[add(10, 10, 10)] * 4, product(12, 1), *KEPT)
    return (ahead.rindex("SF_VC_VV") < ahead.index("SF_VC_V_X") and there.index("SF_VC_V_X") < there.rindex("SF_VC_VV")
            and arrays.rindex("SF_VC_IV") < arrays.index("SF_VC_V_I"))


def _is_told_more(before=(), ways=((),)):
    """Whether the exponent unit is given one more push of eight registers before the pop in front of it, which comes
    behind other work. It holds two such pushes, those `before` them, and one of `ways`, of the block in front."""
    push, late, last = exp(8, 8), [load(16, 0, 8), *[work("ADD", 16, 16, 16, 8)] * 12], len(ways) + 1
    pops = [i for n in range(3 + len(before) + max(map(len, ways)))
            for i in (exp_result(24, 8), store(24, 256 * n, registers=8))]
    lines = [*before, push, push, *late, pops[0], push, *pops[1:]]
    out = _ordered(text(([*ARGUMENTS, splat(8, 8), "BNE %5, $x0, %bb.1"], range(1, last)),
                        *((way, (last,), group(8, 8)) for way in ways), (lines, (), group(8, 8))))
    block = out.partition(f"  bb.{last}:")[2]
    return block.rindex("SF_VC_VV") < block.index("SF_VC_V_X")


def a_unit_is_never_given_more_than_it_has_room_for():
    """Breaks if a push for which its unit has room only behind a pop goes before it, whatever fills the unit: pushes of
    the block, or of a block before it, on any way into it. Its two queues hold four of them."""
    one, two = [exp(8, 8)], [exp(8, 8)] * 2
    return (_is_told_more(one) and not _is_told_more(two) and _is_told_more(ways=(one,))
            and not _is_told_more(ways=(two,)) and _is_told_more(ways=((), one))
            and not _is_told_more(ways=((), two)) and not _is_told_more(ways=(two, ())))


def a_unit_in_a_state_not_known_keeps_its_order():
    """Breaks if a push passes a pop though the unit may hold anything: in a block entered in three states."""
    return not _is_told_more(ways=((), [exp(8, 8)], [exp(8)]))


def a_special_function_finds_the_unit_as_it_was():
    """Breaks if a push that comes behind one, which waits for its operand, goes before it: with more than its output
    queue holds in front of it, the unit would never be through with it."""
    out = _block(splat(8, 8), *[exp(8, 8)] * 2, load(16), *[add(16, 16, 16)] * 12, tanh(20, 16), exp(8, 8),
                 *(i for n in range(3) for i in (exp_result(24, 8), store(24, 256 * n, registers=8))), store(20, 2048),
                 "PseudoRET")
    return out.index("SF_VC_V_IV") < out.rindex("SF_VC_VV")


def an_exchange_gets_no_more_values_than_it_got():
    """Breaks if a push goes before the pop that ends the exchange in front, while that pop's result is on its way: it
    would be one more of its values."""
    out = _block(splat(8), splat(14), exchange(8), exchanged(10), *[work("XOR", 10, 10, 10)] * 6, exchange(14),
                 exchanged(12), *KEPT)
    return out.index("SF_VC_V_I") < out.rindex("SF_VC_IV")


def a_pattern_stays_behind_the_pop_that_closes_a_tile():
    """Breaks if a push that loads a pattern goes before the pop that closes the tile in front, with the work the pop
    comes behind: the pattern goes with that tile, and the shuffle it is for finds none."""
    move, pattern, shuffle = (exchange(of).replace(" 3, 0,", f" 3, {to},").replace(", 4, ", f", {field}, ", 1)
                              for of, to, field in ((8, 0, 0), (14, 0, -8), (14, 16, 2)))
    out = _block(splat(8), splat(14), move, load(16), *[add(16, 16, 16)] * 24, exchanged(10), pattern, shuffle,
                 exchanged(12), *KEPT)
    return out.index("SF_VC_V_I") < out.index("m2, -8, ")


def _sums(number):
    """Sums of v8 that need nothing of each other."""
    return [work("SUB", 16 + 2 * (n % 8), 8, 8) for n in range(number)]


def _starts(told, then=()):
    """The cycle, counted from the first one's, in which a unit gets the last of `told`, all ready at once: the core has
    begun two of the sums behind them and `then` in each cycle before."""
    out = _ordered(text(([*ARGUMENTS, splat(8, 8)], (1,)), ([*told, *then, *_sums(24), "PseudoRET"], (), group(8, 8))))
    return "SF_VC".join(out.split("SF_VC")[:len(told)]).count("VSUB") / 2


def a_unit_starts_no_more_a_cycle_than_it_states():
    """Breaks if one that finds its unit taken goes before arithmetic, which then waits for it."""
    allocated_units.facts("", V6E)
    kept = {unit: scheduler.UNITS[unit]["slots"] for unit in scheduler.UNITS}
    try:
        for unit in kept:
            scheduler.UNITS[unit]["slots"] = {}
        return _starts_by_the_units_rates()
    finally:
        for unit, slots in kept.items():
            scheduler.UNITS[unit]["slots"] = slots


def _starts_by_the_units_rates():
    both = [prep(8, array, inputs) for inputs in (False, True) for array in (0, 1)]
    array = [prep(8), prep(8, inputs=True), weights(8), matmul(8)]
    told = [([exp(8)] * 4, 3), ([exp(8, 8)] * 3, 8), ([exp(8, 8), tanh(2, 8)], 8), ([prep(8), weights(8)] * 2, 9),
            (array, 8), ([*both, weights(8), weights(8, 1)], 2),
            ([lane_index(2)] * 4, 4 // int(V6E.cp["tpu_misc_issue_width"]) - 1)]
    special = [tanh(2, 8), exp(8)]
    pops = _block(splat(8), *array, product(10), product(12), *[add(10, 10, 10)] * 4, *_sums(8), *KEPT)
    return (all(_starts(lines) == cycle for lines, cycle in told) and _starts(special, then=special) == 2
            and pops.index("VADD") < pops.rindex("SF_VC_V_I"))


def the_load_a_long_way_hangs_on_goes_first():
    """Breaks if, of loads the scratchpad serves one after the other, the one the most work waits for is not the first.
    """
    out = _block(load(8), load(10, 64), load(12, 128), load(14, 192), *[add(14, 14, 14)] * 6, store(14), WAIT,
                 "PseudoRET")
    return re.findall(r"from @a \+ (\d+)", out)[0] == "192"


def a_long_way_far_behind_starts_with_what_is_in_front():
    """Breaks if a chain of work starts only when that in front of it, which nothing hangs on, is nearly through."""
    out = _block(splat(8), splat(14), *[work("SUB", 10, 8, 8)] * 40, *[add(14, 14, 14)] * 12, store(14), "PseudoRET")
    return out[:out.index("PseudoVADD")].count("PseudoVSUB") < 8


def a_tile_finds_its_units_idle():
    """Breaks if a push waits for what its unit was told in the tile before: the core stands still between them."""
    out = _block(splat(8), weights(8), WAIT, weights(8), *_sums(8), "PseudoRET")
    return out.rindex("SF_VC_IV") < out.index("VSUB")


def a_result_nothing_reads_binds_nothing():
    """Breaks if two instructions keep their order for a flag that nothing reads."""
    def saturating(to, of):
        return work("SADDU", to, of, of) + ", implicit-def dead $vxsat"
    out = _block(load(8), saturating(10, 8), splat(12), saturating(12, 12), work("XOR", 12, 12, 12), *KEPT)
    return _is_before(out, f"SADDU_VV_M2 undef renamable {group(12)}", f"SADDU_VV_M2 undef renamable {group(10)}")


def the_given_order_stays_where_the_new_one_is_no_shorter():
    """Breaks if instructions are moved for nothing."""
    return _is_before(_block(*LATE, splat(12), WAIT, *KEPT), "VADD", "VMV_V_I")


def the_order_is_the_same_twice():
    """Breaks if the order depends on more than the text."""
    lines = [i for n in range(40) for i in (load(8, 64 * n), add(10, 8, 8), store(10, 128 * n),
                                            *_early((CFG, HALF)[n % 2]), store(12, 128 * n + 64))]
    return _block(*lines, "PseudoRET") == _block(*lines, "PseudoRET")


def _slots(*lines, slots=(2, 2), entered=(), **more):
    """`lines` left in the order given: a wait stands between each two."""
    return _ordered(text(([*ARGUMENTS, *(i for line in lines for i in (line, WAIT)), "PseudoRET"], (), *entered),
                         slots=slots), **more)


def _spilled(out):
    """How many registers at a time `out` stores to its stack, and loads from there."""
    return [[int(n) for n in re.findall(rf"{op}(\d)R.* :: .*%stack", out)] for op in ("VS", "VL")]


def a_spilled_group_goes_in_the_pieces_a_cycle_takes():
    """Breaks if more registers are stored at once than the scratchpad has ports for: no other work goes between."""
    lines = [load(8, 0, 8), spill(8, 0, 8), load(16, 256, 1), spill(16, 1, 1), reload(8, 0, 8), store(8, registers=8),
             reload(16, 1, 1), store(16, 256, registers=1)]
    two, one = (_slots(*lines, slots=(8, 1), machine=m) for m in (V6E, V3))
    return _spilled(two) == [[2] * 4 + [1]] * 2 and _spilled(one) == [[1] * 9] * 2 and _compiled(two)


def a_piece_nothing_was_written_to_is_not_stored():
    """Breaks if llc has to refuse a store of registers that hold nothing, or if one that holds something is lost."""
    lines = [spill(8, 0, 4), reload(8, 0, 4), store(8), store(10, 64)]
    half = _slots(load(8), *lines[:3], slots=(4,))
    behind = _slots(load(8), CALL, load(10), *lines[:2], lines[3], slots=(4,))
    entered = _slots(*lines, slots=(4,), entered=(group(8, 4),))
    lost = _slots(load(8), load(10), "dead " + splat(10), *lines[:3], slots=(4,))
    return ([len(_spilled(out)[0]) for out in (half, behind, entered, lost)] == [1, 1, 2, 1]
            and _compiled(half) and _compiled(behind) and _compiled(lost))


def a_group_held_over_a_call_is_stored():
    """Breaks if what llc puts in front of a call is taken for the call, behind which no vector register holds
    anything."""
    out = _slots(load(8, 0, 4), "ADJCALLSTACKDOWN 0, 0, implicit-def dead $x2, implicit $x2", spill(8, 0, 4), CALL,
                 "ADJCALLSTACKUP 0, 0, implicit-def dead $x2, implicit $x2", reload(8, 0, 4), store(8, registers=4),
                 slots=(4,))
    return _spilled(out) == [[2, 2]] * 2


def slots_not_held_at_once_share_their_rows():
    """Breaks if every spilled vector keeps bytes of its own, or if two held at once lie in the same."""
    puts, takes = (load(8), spill(8, 0)), (load(10, 64), spill(10, 1))
    both, one = (_slots(*lines) for lines in ((*puts, *takes, reload(8, 0), store(8), reload(10, 1), store(10, 64)),
                                              (*puts, reload(8, 0), store(8), *takes, reload(10, 1), store(10, 64))))
    return _frame(both) == {2: 4} and _frame(one) == {2: 2} and _compiled(both) and _compiled(one)


def a_slot_kept_over_a_loop_is_not_shared():
    """Breaks if a slot is free behind its last reader of a block, though the loop's next trip reads it."""
    loop = [reload(8, 0), store(8), load(10, 64), spill(10, 1), reload(10, 1), store(10, 64), "BNE %5, $x0, %bb.1"]
    return _frame(_ordered(text(([load(8), spill(8, 0)], (1,)), (loop, (1, 2)), ([], ()), slots=(2, 2)))) == {2: 4}


def a_slot_kept_over_an_empty_block_is_not_shared():
    """Breaks if a slot is free in the block behind one without instructions, though that block reads it."""
    last = [load(10, 64), spill(10, 1), reload(10, 1), store(10, 64), reload(8, 0), store(8), "PseudoRET"]
    blocks = ([load(8), spill(8, 0)], (1,)), ([], (2,)), (last, ())
    return _frame(_ordered(text(*blocks, slots=(2, 2)))) == {2: 4}


def a_slot_lies_within_one_addresss_reach():
    """Breaks if a stack object is longer than one ADDI reaches, or a slot lies over the end of one."""
    slots = (4, *[8] * 8, 1)
    out = _slots(*(i for n, r in enumerate(slots) for i in (load(8, 256 * n, r), spill(8, n, r))),
                 *(i for n, r in enumerate(slots) for i in (reload(8, n, r), store(8, 256 * n, registers=r))),
                 slots=slots)
    offsets = [int(byte) for byte in re.findall(r"= ADDI %\d+, (\d+)$", out, re.M)]
    return sorted(_frame(out).values()) == [5, 64] and max(offsets) < 2048


def a_group_longer_than_one_addresss_reach_keeps_its_object():
    """Breaks if two registers of 16,384 bits each are cut into two stack objects."""
    machine = target.load("tpuv6e")
    machine.isa = ["zvl16384b" if e.startswith("zvl") else e for e in machine.isa]
    out = _ordered(text(([*ARGUMENTS, load(8), spill(8, 0), reload(8, 0), store(8), "PseudoRET"], ()), slots=(2,)),
                   machine)
    return _frame(out) == {0: 2}


def a_slot_whose_address_is_read_keeps_its_object():
    """Breaks if a slot is moved that something else may read, or that is read in halves."""
    def frame(*lines):
        return _frame(_slots(load(8), spill(8, 0), spill(8, 1), *lines, reload(10, 1), store(10)))
    return (frame("%5:gpr = ADDI %stack.0, 0", "SD %5, %2, 0 :: (store (s64) into @b)") == {0: 2, 2: 2}
            and frame(reload(12, 0, 1), store(12, registers=1)) == {0: 2, 2: 2} and frame(reload(12, 0)) == {2: 4})


CASES = [v for v in list(globals().values()) if callable(v) and getattr(v, "__module__", "") == __name__
         and not v.__name__.startswith("_")]

if __name__ == "__main__":
    failed = [c.__name__ for c in CASES if not c()]
    for c in CASES:
        print("FAIL" if c.__name__ in failed else "ok  ", c.__name__)
    sys.exit(bool(failed))
