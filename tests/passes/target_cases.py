"""A subtarget lowers by its target (a driver.stage.Stage): what a new target writes, and where a target
that writes no unit stops a kernel. python3 tests/passes/target_cases.py        exit 0 iff every case holds"""
import os
import subprocess
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pytorchsim_triton_compiler.contract import target as _target  # noqa: E402
from pytorchsim_triton_compiler.pipeline import target_specific as targets  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import compiler as tpu  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific import target  # noqa: E402


def _machine(name, *isa):
    accel = next((e for e in isa if _target.is_accel(e)), None)
    return types.SimpleNamespace(name=name, isa=["m", "a", "f", "d", "c", "v", "zvl256b", *isa],
                                 target=targets.subtargets().get(accel))


def every_accelerator_a_target_lists_runs_that_target():
    members = [e for e, f in targets.subtargets().items() if f == "tpu"]
    assert members, targets.subtargets()
    for accel in members:
        assert type(target(_machine(accel, accel))) is tpu.TpuTarget, accel


def a_slot_starts_where_a_line_of_the_vector_units_memory_does():
    """Breaks if a scratchpad buffer may start inside a line, each register it holds then in two of them, or if a machine
    that states no line has its slots start at anything but a register's boundary."""
    import copy
    from pytorchsim_triton_compiler.contract import machine
    t = copy.copy(machine.subtarget())
    assert t.slot_align % t.gem5["vpu_cache_line_bytes"] == 0 and t.slot_align % (t.vlen_bits // 8) == 0, t.slot_align
    t.gem5 = {}
    assert t.slot_align == t.vlen_bits // 8, t.slot_align


# A target that writes only the passes data movement, bank view and layout conversions need, borrowed from the
# tpu target; the case kernel run through the suite's driver (QEMU and the torch compare).
_MINIMAL = r"""
import os, runpy, sys
root, case, work = sys.argv[1:4]
sys.path.insert(0, root)
from pytorchsim_triton_compiler.pipeline import target_specific as targets
from pytorchsim_triton_compiler.pipeline.stage import Stage
from pytorchsim_triton_compiler.pipeline.target_specific.tpu.compiler import TpuTarget
TPU = TpuTarget()

class Minimal(Stage):
    CODEGEN = "riscv"

    PASSES = tuple(m for m in TPU.PASSES if m.__name__.endswith((
        'legalize_float_types', 'legalize_vectors', 'lower_program_id', 'lower_transfer', 'lower_wait',
        'verify_lowered_ops')))

targets._TARGETS["tpu"] = Minimal()
sys.argv = ["pytorchsim-compile", case, "--workdir", work]
runpy.run_path(os.path.join(root, "tests", "pytorchsim-compile"), run_name="__main__")
"""


def _minimal(case):
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        out = subprocess.run([sys.executable, "-c", _MINIMAL, ROOT,
                              os.path.join(ROOT, "tests", "cases", case), d],
                             capture_output=True, text=True, cwd=ROOT)
    return out.stdout + out.stderr


def a_target_that_writes_only_the_data_movement_passes_runs_a_kernel_that_needs_no_unit():
    said = _minimal("smoke/add.py")
    assert "ALL STAGES PASSED" in said, said[-3000:]


def a_unit_op_the_target_does_not_lower_is_refused_by_the_pass_that_asks_it():
    said = _minimal("smoke/gemm.py")
    assert "pytorchsim-verify-lowered-ops left" in said, said[-3000:]
    assert "pytorchsim.dot" in said, said[-3000:]


def a_target_s_dialect_is_registered_from_its_own_directory():
    """Breaks if the tpu target's dialect is not the one the build registers from targets/tpu/CMakeLists.txt
    (an op of it unregistered, or not told a target's op), if a common op counts as a target's, if discovery
    misses targets/tpu, or if the operand table and the build's stamp leave the target's ops out."""
    from pytorchsim_triton_compiler.pipeline import toolchain
    toolchain.ensure_bindings()
    from mlir import ir
    from pytorchsim_triton_compiler.dialect import pytorchsim
    from pytorchsim_triton_compiler.pipeline.target_specific.tpu import pytorchsim_tpu
    pytorchsim.register()
    tpu = os.path.join(ROOT, "pytorchsim_triton_compiler", "targets", "tpu")
    assert os.path.exists(os.path.join(tpu, "CMakeLists.txt")), tpu
    assert targets.names() == ("host", "tpu"), targets.names()
    text = ("func.func @f(%m: memref<1x4xbf16, 1>) {\n"
            '  %w = "pytorchsim_tpu.packed_view"(%m) : (memref<1x4xbf16, 1>) -> memref<1x2xi32, 1>\n'
            '  %v = "pytorchsim.bank_view"(%m) : (memref<1x4xbf16, 1>) -> memref<1x4xbf16, 1>\n'
            '  %l = "pytorchsim.lane_id"() <{lanes = 4 : i64}> : () -> vector<4xi32>\n  return\n}\n')
    with ir.Context(), ir.Location.unknown():
        m = ir.Module.parse(text)
        ops = list(m.body.operations[0].regions[0].blocks[0].operations)
        assert isinstance(ops[0].opview, pytorchsim_tpu.PackedViewOp), ops[0]
        assert isinstance(ops[1].opview, pytorchsim.BankViewOp), ops[1]
        assert pytorchsim.is_target_op(ops[0]) and not pytorchsim.is_target_op(ops[1])
        assert not pytorchsim.is_target_op(ops[2]) and not pytorchsim.is_target_op(ops[3])
        assert pytorchsim.operand_number(ops[0], "bank") == 0
        assert pytorchsim.operand_number(ops[1], "source") == 0
    stamp = pytorchsim._load_generated("_pytorchsim_stamp")
    td = "targets/tpu/include/Dialect/PyTorchSimTpu/IR/PyTorchSimTpuOps.td"
    assert td in stamp.SOURCE_SHA256 and "dialect/src/lib/Effects.cpp" in stamp.SOURCE_SHA256, stamp.SOURCE_SHA256


_ANCHOR = r"""
import os, sys, tempfile
from pytorchsim_triton_compiler.pipeline.frontend import frontend as triton_compile
from triton._C.libtriton import ir, passes
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import make_backend
ctx = ir.context(); ir.load_dialects(ctx); make_backend(GPUTarget("cpu", 0, 0)).load_dialects(ctx)
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "k.mlir")
    open(p, "w").write('module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, '
                       '"ttg.threads-per-warp" = 128 : i32} { tt.func @k() { tt.return } }')
    pm = ir.pass_manager(ctx)
    triton_compile._anchor(pm, passes, 128, anchor=sys.argv[1])
    pm.run(ir.parse_mlir_module(p, ctx), p)
print("ANCHORED")
"""


def _anchored(option):
    from pytorchsim_triton_compiler.pipeline import toolchain
    env = toolchain.triton_env()
    env["PYTHONPATH"] = ROOT + os.pathsep + env["PYTHONPATH"]
    got = subprocess.run([sys.executable, "-c", _ANCHOR, option], env=env, capture_output=True, text=True)
    return got.stdout + got.stderr


def a_target_s_lane_reduces_are_stated_once_and_the_anchor_reads_them_by_its_dialect():
    """Breaks if the tpu target's lowering and the TritonGPU anchor read the XLU's lane reduces from two
    places (the anchor handed op names and a type spelling again), or if the anchor takes a dialect no target
    has."""
    from pytorchsim_triton_compiler.dialect import pytorchsim
    from pytorchsim_triton_compiler.pipeline.target_specific.tpu import pytorchsim_tpu
    from pytorchsim_triton_compiler.pipeline.frontend import frontend
    from pytorchsim_triton_compiler.pipeline.target_specific.tpu import xlu
    folds = pytorchsim.cross_lane_folds(pytorchsim_tpu.DIALECT)
    from pytorchsim_triton_compiler.support.math_ops import EXTREMES
    assert xlu.XLU_FOLDS == {EXTREMES.get(name, name): f.fold for name, f in folds.items()}, xlu.XLU_FOLDS
    assert xlu.XLU_FOLDS_DROPPING_NAN == {"arith.maxnumf", "arith.minnumf"}, xlu
    assert f"target={pytorchsim_tpu.DIALECT}" in frontend.anchor_options().split()
    try:
        pytorchsim.cross_lane_folds("pytorchsim_notarget")
    except ValueError:
        pass
    else:
        raise AssertionError("a dialect no target registers has lane reduces")
    assert "ANCHORED" in _anchored(frontend.anchor_options())
    said = _anchored("target=pytorchsim_notarget")
    assert "ANCHORED" not in said and "is no registered target's dialect" in said, said[-1500:]


CASES = [a_slot_starts_where_a_line_of_the_vector_units_memory_does,
         a_target_s_dialect_is_registered_from_its_own_directory,
         a_target_s_lane_reduces_are_stated_once_and_the_anchor_reads_them_by_its_dialect,
         every_accelerator_a_target_lists_runs_that_target,
         a_target_that_writes_only_the_data_movement_passes_runs_a_kernel_that_needs_no_unit,
         a_unit_op_the_target_does_not_lower_is_refused_by_the_pass_that_asks_it]

if __name__ == "__main__":
    failed = 0
    for case in CASES:
        try:
            case()
            print(f"ok    {case.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {case.__name__}: {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)
