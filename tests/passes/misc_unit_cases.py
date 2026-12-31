"""The Misc unit's compute instructions (to_vcix.MISC_ENCODINGS; Coprocessor examples/tpu/misc.hpp): each op is written
as its own, the scheduler knows every one, and none keeps a place among the instructions of the other units.
    python3 tests/passes/misc_unit_cases.py        exit 0 iff every case holds"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pytorchsim_triton_compiler.pipeline import toolchain  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import to_vcix  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.generic_sched import scheduler  # noqa: E402
from pytorchsim_triton_compiler.support.ir_utils import const_int, walk  # noqa: E402

WORDS = "vector<32xi32>"
TWO, ONE = f"({WORDS}, {WORDS}, i64) -> {WORDS}", f"({WORDS}, i64) -> {WORDS}"
# op -> (the form behind sf.vc.v., the constants it carries besides its length: the opcode and its fields)
OPS = {
    f'"pytorchsim_tpu.misc.lane_idx"(%n) : (i64) -> {WORDS}': ("i", 0, 0, 0),
    f'"pytorchsim_tpu.misc.minimum"(%w, %w, %n) : {TWO}': ("vv", 0),
    f'"pytorchsim_tpu.misc.maximum"(%w, %w, %n) : {TWO}': ("vv", 1),
    f'"pytorchsim_tpu.misc.pack"(%w, %w, %n) : {TWO}': ("vv", 2),
    f'"pytorchsim_tpu.misc.pack_interleaved"(%w, %w, %n) : {TWO}': ("vv", 3),
    f'"pytorchsim_tpu.misc.unpack_lo"(%w, %n) : {ONE}': ("iv", 2, 8),
    f'"pytorchsim_tpu.misc.unpack_hi"(%w, %n) : {ONE}': ("iv", 2, 9),
    f'"pytorchsim_tpu.misc.unpack_b11"(%b) : (vector<32xi8>) -> {WORDS}': ("iv", 2, 10)}


def _written(op):
    """The instruction to_vcix writes `op` as."""
    m = ir.Module.parse(f"""func.func @f(%w: {WORDS}, %b: vector<32xi8>, %x: vector<32xf32>) -> {WORDS} {{
  %n = arith.constant 32 : i64
  %r = {op}
  return %r : {WORDS}
}}""")
    to_vcix.run(m)
    assert m.operation.verify()
    call, = [o for o in walk(m.operation) if o.name == "llvm.call_intrinsic" or o.name.startswith("vcix.")]
    return m, call


def each_op_is_its_instruction():
    """Breaks if an op is written as another instruction of the unit, or as the exponent unit's of the same form and
    opcode."""
    for op, (form, *constants) in OPS.items():
        m, call = _written(op)
        assert call.name == "llvm.call_intrinsic", call
        assert ir.StringAttr(call.attributes["intrin"]).value == f"llvm.riscv.sf.vc.v.{form}", call
        scalars = [const_int(v) for v in call.operands if not isinstance(v.type, ir.VectorType)]
        assert scalars == [*constants, 32], (op, scalars)


def none_waits_for_another_unit():
    """Breaks if an instruction does not say that it touches nothing: llc then keeps it behind every push and pop
    before it, and those behind it in their place. The exponent unit's pop does touch something."""
    for op in OPS:
        m, call = _written(op)
        assert pytorchsim.effects_list(call) == [], (op, call)
    m, pop = _written(f'"pytorchsim_tpu.eup.pop"() : () -> {WORDS}')
    assert pytorchsim.effects_list(pop) != [], pop


def the_scheduler_knows_every_one():
    """Breaks if an instruction is counted as work of the core's vector ALU, for want of its unit's declaration."""
    for accel in ("pytorchsim_tpuv3", "pytorchsim_tpuv6e"):
        scheduler.load_units(scheduler.machine_units(accel))
        assert {op.split('"')[1] for op in OPS} <= set(scheduler.PURE), accel


CASES = [each_op_is_its_instruction, none_waits_for_another_unit, the_scheduler_knows_every_one]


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
