"""A subtarget lowers by its target (a driver.stage.Stage): what a new target writes, and where a target
that writes no unit stops a kernel. python3 tests/passes/target_cases.py        exit 0 iff every case holds"""
import json
import os
import subprocess
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pytorchsim_triton_compiler.contract import target as _target  # noqa: E402
from pytorchsim_triton_compiler.pipeline import target_specific as targets  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific.tpu import compiler as tpu  # noqa: E402
from pytorchsim_triton_compiler.pipeline import target_independent as transform  # noqa: E402
from pytorchsim_triton_compiler.pipeline.target_specific import target  # noqa: E402
from pytorchsim_triton_compiler.contract.target import PassGateError  # noqa: E402


def _machine(name, *isa):
    accel = next((e for e in isa if _target.is_accel(e)), None)
    return types.SimpleNamespace(name=name, isa=["m", "a", "f", "d", "c", "v", "zvl256b", *isa],
                                 target=targets.subtargets().get(accel))


def _refused(fn):
    try:
        fn()
    except PassGateError as e:
        return str(e)
    raise AssertionError("taken")


def the_tpu_target_is_the_v6e_s_and_its_passes_are_the_stage_s():
    assert type(target(_machine("v", "pytorchsim_tpuv6e"))) is tpu.TpuTarget
    t = tpu.TpuTarget()
    assert [m.__name__.rsplit('.', 1)[-1] for m in t.PASSES] == [
        "legalize_float_types", "legalize_vectors", "lower_convert_layout", "lower_dot", "lower_reduction",
        "narrow_index_vectors", "lower_lane_id", "lower_lane_broadcast", "lower_step", "lower_distributed_reduction", "lower_gather",
        "lower_math", "lower_bank_view", "lower_program_id", "legalize_transfers", "schedule_unit_instructions",
        "verify_scratchpad_containment", "lower_strided_load",
        "lower_strided_store", "lower_transfer", "lower_wait", "to_vcix", "verify_lowered_ops"], t.PASSES


def every_accelerator_a_target_lists_runs_that_target():
    members = [e for e, f in targets.subtargets().items() if f == "tpu"]
    assert members, targets.subtargets()
    for accel in members:
        assert type(target(_machine(accel, accel))) is tpu.TpuTarget, accel


def an_isa_naming_no_accelerator_or_an_unknown_one_has_no_target():
    said = _refused(lambda: target(_machine("plain")))
    assert "names no accelerator" in said and "plain" in said, said
    said = _refused(lambda: target(_machine("y", "pytorchsim_tpuv9")))
    assert "pytorchsim_tpuv9" in said and "no target lists it" in said, said


def the_transform_runs_no_pass_of_the_target():
    assert not any(".targets." in p.__name__ for p in transform.TargetIndependent.PASSES)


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

    PASSES = TPU.PASSES[:2] + tuple(m for m in TPU.PASSES if m.__name__.endswith(('lower_program_id', 'lower_transfer', 'lower_wait', 'verify_lowered_ops')))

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


_NO_TARGET = r"""
import copy, json, sys, tempfile
sys.path.insert(0, sys.argv[1])
from pytorchsim_triton_compiler import cli
from pytorchsim_triton_compiler.contract import machine
t = copy.copy(machine.subtarget())
t.isa, t.name = [e for e in t.isa if e != "pytorchsim_tpuv6e"], "no-target"
machine._LAZY["SUBTARGET"] = t
d = tempfile.mkdtemp()
print("NO-TARGET " + json.dumps({"rc": cli.main([sys.argv[2], "--workdir", d, "--to", "target-independent"])}))
"""


def a_subtarget_without_a_target_is_refused_before_any_stage_runs():
    out = subprocess.run([sys.executable, "-c", _NO_TARGET, ROOT,
                          os.path.join(ROOT, "tests", "cases", "smoke", "add.py")],
                         capture_output=True, text=True)
    said = out.stdout + out.stderr
    assert "names no accelerator" in said and "no-target" in said, said
    assert "[1/" not in said, said      # no stage started
    got = next((ln for ln in out.stdout.splitlines() if ln.startswith("NO-TARGET ")), None)
    assert got is None or json.loads(got[10:])["rc"] != 0, said


def the_stage_list_and_the_log_name_the_passes_that_ask_the_target():
    import tempfile
    env = dict(os.environ, PYTORCHSIM_COMPILE_TARGET="tpuv6e")
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pytorchsim-compile"),
                          "--list-stages"], env=env, capture_output=True, text=True).stdout
    assert ("pytorchsim-legalize-float-types -> pytorchsim-legalize-vectors -> pytorchsim-lower-convert-layout -> "
            "pytorchsim-lower-dot -> "
            "pytorchsim-lower-reduction -> pytorchsim-narrow-index-vectors -> pytorchsim-lower-lane-id -> "
            "pytorchsim-lower-lane-broadcast -> pytorchsim-lower-step -> "
            "pytorchsim-lower-distributed-reduction -> pytorchsim-lower-gather -> "
            "pytorchsim-lower-math -> pytorchsim-lower-bank-view -> "
            "pytorchsim-lower-program-id -> pytorchsim-legalize-transfers -> pytorchsim-schedule-unit-instructions -> "
            "pytorchsim-verify-scratchpad-containment -> pytorchsim-lower-strided-load -> pytorchsim-lower-strided-store -> "
            "pytorchsim-lower-transfer -> pytorchsim-lower-wait -> pytorchsim-to-vcix -> "
            "pytorchsim-verify-lowered-ops") in out, out
    assert "convert-pytorchsim-extern-to-vcix -> " in out, out
    assert any(ln.split()[:1] == ["tog"] for ln in out.splitlines()), out
    host = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pytorchsim-compile"),
                           "--list-stages", "--target", "host"], env=env, capture_output=True, text=True).stdout
    assert "pytorchsim-lower-convert-layout -> pytorchsim-lower-dot" in host, host
    assert "pytorchsim-legalize-float-types -> pytorchsim-legalize-vectors" in host, host
    assert "pytorchsim-lower-bank-view" not in host \
        and not any(ln.split()[:1] == ["tog"] for ln in host.splitlines()), host
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pytorchsim-compile"),
                        os.path.join(ROOT, "tests", "cases", "smoke", "gemm.py"), "--workdir", d,
                        "--to", "target-specific"], env=env, capture_output=True, check=True)
        log = open(os.path.join(d, "stage.log")).read()
    assert "[target-specific] PASSES for tpuv6e " in log and "pytorchsim-lower-dot" in log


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
    assert frontend.anchor_options() == f"target={pytorchsim_tpu.DIALECT}"
    try:
        pytorchsim.cross_lane_folds("pytorchsim_notarget")
    except ValueError:
        pass
    else:
        raise AssertionError("a dialect no target registers has lane reduces")
    assert "ANCHORED" in _anchored(frontend.anchor_options())
    said = _anchored("target=pytorchsim_notarget")
    assert "ANCHORED" not in said and "is no registered target's dialect" in said, said[-1500:]


def a_pass_s_mlir_name_is_one_rule_of_its_file_name():
    """Breaks if a pass's name is decided by probing for an upstream dialect: a module of a codegen (or
    converting <a>_to_<b>, outside a target) is convert-<name>, any other takes the
    pytorchsim- prefix, an upstream dialect's name at its head included; or if a pass's FORBIDS is not read from
    its module."""
    from pytorchsim_triton_compiler.support.passes import dump_name, forbids, pass_name
    from pytorchsim_triton_compiler.pipeline.common import pytorchsim_extern_to_vcix
    from pytorchsim_triton_compiler.pipeline.target_specific.tpu import legalize_vectors
    base = "pytorchsim_triton_compiler.pipeline"
    to_llvm = f"{base}.codegen.to_llvm"
    reserve = f"{base}.codegen.riscv.reserve_scratchpad"
    assert pass_name(to_llvm) == "convert-to-llvm" and dump_name(to_llvm) == "to-llvm"
    assert pass_name(reserve) == "convert-reserve-scratchpad" and dump_name(reserve) == "riscv-reserve-scratchpad"
    assert pass_name(f"{base}.target_independent.tts_to_pytorchsim") == "convert-tts-to-pytorchsim"
    assert pass_name(f"{base}.target_specific.host.erase_scratchpad_space") == "pytorchsim-erase-scratchpad-space"
    assert dump_name(f"{base}.target_specific.host.erase_scratchpad_space") == "host-erase-scratchpad-space"
    assert pass_name(f"{base}.tog.lower_waits") == "togsim-lower-waits"
    assert pass_name("vectorize") == "pytorchsim-vectorize"
    assert pass_name("arith_cleanup") == "pytorchsim-arith-cleanup"
    assert forbids(legalize_vectors)[0] and forbids(legalize_vectors)[1]
    assert pass_name(pytorchsim_extern_to_vcix) == "convert-pytorchsim-extern-to-vcix"
    assert forbids(pytorchsim_extern_to_vcix)[1].endswith(os.path.join("common", "pytorchsim_extern_to_vcix.py"))


CASES = [the_tpu_target_is_the_v6e_s_and_its_passes_are_the_stage_s,
         a_target_s_dialect_is_registered_from_its_own_directory,
         a_target_s_lane_reduces_are_stated_once_and_the_anchor_reads_them_by_its_dialect,
         every_accelerator_a_target_lists_runs_that_target,
         an_isa_naming_no_accelerator_or_an_unknown_one_has_no_target,
         the_transform_runs_no_pass_of_the_target,
         a_target_that_writes_only_the_data_movement_passes_runs_a_kernel_that_needs_no_unit,
         a_unit_op_the_target_does_not_lower_is_refused_by_the_pass_that_asks_it,
         a_subtarget_without_a_target_is_refused_before_any_stage_runs,
         the_stage_list_and_the_log_name_the_passes_that_ask_the_target,
         a_pass_s_mlir_name_is_one_rule_of_its_file_name]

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
