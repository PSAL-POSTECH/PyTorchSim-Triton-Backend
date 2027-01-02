"""The units' declarations say of an instruction in llc's machine IR what they say of the op of the tpu's dialect it was
written from: as order_check reads the text, and as the pass that orders it does.
    python3 tests/passes/unit_instruction_cases.py        exit 0 iff every case holds"""
import os
import subprocess
import sys
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
os.environ["PYTORCHSIM_COMPILE_TARGET"] = "tpuv6e"     # the cases are about its units
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from mlir.dialects import arith, vector  # noqa: E402
from pytorchsim_triton_compiler.contract import machine  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.codegen import to_llvm  # noqa: E402
from pytorchsim_triton_compiler.pipeline.codegen.riscv import build, order_allocated  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import lower_math, pytorchsim_tpu as tpu  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import to_vcix  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import allocated_units  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import scheduler  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.lower_dot import (  # noqa: E402
    FORMAT_BF16, FORMAT_E4M3, POP_SINGLES)
from pytorchsim_triton_compiler.support.ir_utils import const_int, walk  # noqa: E402
from runtime import order_check  # noqa: E402

pytorchsim.register()

KERNEL = """func.func @k(%m: memref<4096xi32, 1>, %b: memref<16xi8, 1>) {
  %c0 = arith.constant 0 : index
  %n = arith.constant 16 : i64
  %words = vector.load %m[%c0] : memref<4096xi32, 1>, vector<16xi32>
  %floats = arith.bitcast %words : vector<16xi32> to vector<16xf32>
  %bytes = vector.load %b[%c0] : memref<16xi8, 1>, vector<16xi8>
  return
}"""


def _matrix_unit(words, _floats, _bytes, n):
    for array, held in enumerate((FORMAT_BF16, FORMAT_E4M3 | to_vcix.E5M2_RD)):
        tpu.MxuPrepOp(words, n, held, False, array=array)
        tpu.MxuPushOp(words, n, held, False, array=array)
        tpu.MxuPrepMskOp(words, n, n, held, array=array)
        tpu.MxuPushXposeOp(words, n, held, True, array=array)
        for latch in (True, False):
            tpu.MxuPrepOp(words, n, held, True, array=array)
            tpu.MxuMatmulOp(words, n, held, latch, array=array)
    return [tpu.MxuPopOp(words.type, n, upper, POP_SINGLES, array=array, add=add)
            for upper, array, add in ((False, 0, None), (True, 1, None), (True, 0, True), (False, 1, None))]


def _exponent_unit(_words, floats, _bytes, _n):
    for name in to_vcix.EUP_ENCODINGS:
        push = tpu.EupPushOp(floats)
        push.operation.attributes[lower_math.EUP_FUNCTION] = ir.StringAttr.get(name)
        yield tpu.EupPopOp(floats.type)
    for name in to_vcix.SFU_ENCODINGS:
        yield getattr(tpu, f"Sfu{name.capitalize()}Op")(floats.type, floats)


def _exchange_units(words, _floats, _bytes, n):
    def pop(mode, unit):
        return tpu.XluPopOp(words.type, n, mode, unit=unit)
    tpu.XluSetPatternOp(words, n)
    for mode, unit, last in (("permute", None, None), ("gather", 1, True), ("transpose", None, True)):
        tpu.XluPushOp(words, n, mode, unit=unit, last=last)
        yield pop(mode, unit)
    for kind, unit, last in (("max", None, True), ("sum", 1, None), ("min", None, True)):
        tpu.XluPushReduceOp(words, n, kind, unit=unit, last=last)
        yield pop("reduce", unit)


def _misc_unit(words, floats, bytes_, n):
    return [tpu.MiscLaneIdxOp(words.type, n), tpu.MiscPackOp(words.type, floats, floats, vl=n),
            tpu.MiscPackInterleavedOp(words.type, floats, floats, vl=n),
            tpu.MiscUnpackLoOp(floats.type, words, n), tpu.MiscUnpackHiOp(floats.type, words, n),
            tpu.MiscUnpackB11Op(floats.type, bytes_), tpu.MiscMinimumOp(floats.type, floats, floats, n),
            tpu.MiscMaximumOp(floats.type, floats, floats, n)]


def _module(ops):
    """A function of the ops `ops` makes of its words, floats, bytes and their number, the results stored."""
    module = ir.Module.parse(KERNEL)
    block = next(o for o in walk(module.operation) if o.name == "func.func").regions[0].blocks[0]
    c0, n, words, floats, bytes_ = (o.results[0] for o in list(block.operations)[:-1])
    with ir.InsertionPoint.at_block_terminator(block):
        for k, op in enumerate(ops(words, floats, bytes_, n)):
            at = arith.ConstantOp(c0.type, 16 * k).result
            vector.StoreOp(arith.BitcastOp(words.type, op.result).result, block.arguments[0], [at])
    return module


UNITS = (_matrix_unit, _exponent_unit, _exchange_units, _misc_unit)


def _answers(ops, c):
    """[(its unit, its role, its Step, the parts of its unit it takes to start)] of each of `ops`, (an op, its unit, its
    role), in their order."""
    states, out = {name: unit["start"](c) for name, unit in scheduler.UNITS.items()}, []
    for number, (op, name, role) in enumerate(ops):
        unit = scheduler.UNITS[name]
        step = unit["step"](op, role, states[name], number if role == "push" else None, c)
        states[name] = step["state"]
        out.append((name, role, step, unit["starts"] and unit["starts"](op, role, c)))
    return out


def _of_ops(module):
    """The answers for the unit ops of `module`."""
    target = machine.subtarget()
    taken = [(op, scheduler.role_of(op) or scheduler.pure_role(op)) for op in walk(module.operation)]
    return _answers([(op, *by[:2]) for op, by in taken if by],
                    scheduler.Ctx(ir, const_int, lambda: target.vlen_bits, target))


def _machine_code(module):
    """`module` in llc's machine IR, where the pass orders it."""
    to_llvm.run(to_vcix.run(module))
    target = machine.subtarget()
    ll = subprocess.run([toolchain.MLIR_TRANSLATE, "-mlir-to-llvmir"], input=str(module), capture_output=True,
                        text=True, check=True).stdout
    return subprocess.run([toolchain.LLC, f"-march={target.llc_march()}", f"-mattr={target.llc_mattr()}",
                           f"--riscv-v-vector-bits-max={target.vlen_bits}", *build.LLC_SCHEDULE_FLAGS,
                           f"-stop-after={order_allocated.PASS}", "-o", "-"], input=ll, capture_output=True, text=True,
                          check=True).stdout


def _as_checked(mir):
    """The answers for the unit instructions of `mir` as order_check reads them, which are none of an op without state.
    """
    target = machine.subtarget()
    units, (function,) = order_check.Units(target), order_check.functions(mir, target.vlen_bits).values()
    read = [units.of(i, function) for b in function.blocks for i in b.instructions]
    return _answers([(op, op.unit, op.role) for op in read if op], units.c)


def _as_ordered(mir):
    """The answers for the unit instructions of `mir` as the pass reads them."""
    target, facts = machine.subtarget(), allocated_units.facts
    with mock.patch.object(allocated_units, "facts", side_effect=facts) as asked:
        order_allocated.order(mir, target)
    read = [allocated_units._Instruction(*told) for block, _ in asked.call_args[0][0] for told in block]
    return _answers([(i, i.unit, i.role) for i in read], allocated_units._Ctx(target))


def _refuse_other(answers, of_ops):
    """An assertion fails unless `answers` are those the dialect's ops got."""
    apart = next((pair for pair in zip(of_ops, answers) if pair[0] != pair[1]), None)
    assert len(of_ops) == len(answers) and not apart, (len(of_ops), len(answers), apart)


def the_cases_hold_every_op_a_unit_takes():
    """Breaks if an op of a unit is left out of those above."""
    given = {op.name for ops in UNITS for op in walk(_module(ops).operation)}
    left = {op for op in to_vcix.TO_VCIX if op in scheduler.ROLES or op in scheduler.PURE} - given
    assert not left, left


def an_instruction_is_to_its_unit_what_the_op_it_was_written_from_is():
    """Breaks if a unit's instruction is taken for another, or one of its fields is read from another's place."""
    for ops in UNITS:
        of_ops, mir = _of_ops(_module(ops)), _machine_code(_module(ops))
        _refuse_other(_as_checked(mir), [a for a in of_ops if a[1] != "pure"])
        _refuse_other(_as_ordered(mir), of_ops)


CASES = [the_cases_hold_every_op_a_unit_takes, an_instruction_is_to_its_unit_what_the_op_it_was_written_from_is]


def main():
    failed = 0
    scheduler.load_units(scheduler.machine_units(machine.subtarget().accel))
    for case in CASES:
        try:
            with ir.Context(), ir.Location.unknown():
                case()
            print(f"PASS  {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {str(e)[:2000]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
