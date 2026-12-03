"""The generic unit scheduler (compiler.unit_scheduler: generic) in compiles: a machine file that states a
`compiler:` mapping without the key builds as the default machine does (no fixed order, llc's schedulers on, the key
out of the kernel object); on, a kernel compiles with its order fixed for llc; a stream broken on purpose -- a pop
removed, a vmatprep issued twice -- is refused at compile time (the scheduler's Refused, Reason.UNIT_SCHEDULE),
while its unbroken twin compiles; and a reduce unit whose program order pushes past its budget compiles with an order
that keeps within it.
python3 tests/passes/generic_sched_cases.py"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pytorchsim_triton_compiler import toolchain  # noqa: E402
from pytorchsim_triton_compiler.contract import failure as _failure, target as _target  # noqa: E402
from pytorchsim_triton_compiler.contract.stop import Reason  # noqa: E402

toolchain.ensure_bindings()
from mlir import ir  # noqa: E402
from pytorchsim_triton_compiler.dialect import pytorchsim  # noqa: E402,F401  (registers the dialects)
from pytorchsim_triton_compiler.codegen.build import FIXED_ORDER, FIXED_ORDER_LLC  # noqa: E402
from pytorchsim_triton_compiler.targets.tpu import convert_pytorchsim_to_pytorchsim_tpu  # noqa: E402
from pytorchsim_triton_compiler.targets.tpu import schedule_mxu_stream as sms  # noqa: E402
from pytorchsim_triton_compiler.passes import pass_name  # noqa: E402
from pytorchsim_triton_compiler.passes.lower import module_states  # noqa: E402
from pytorchsim_triton_compiler.targets.tpu.generic_sched.scheduler import Refused  # noqa: E402

GEMM = os.path.join(ROOT, "tests", "cases", "mechanism", "tile", "tile_gemm_streamed_few_inputs.py")
KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generic_sched_kernels")
LOWER_DUMP = f"01-{pass_name(convert_pytorchsim_to_pytorchsim_tpu)}.mlir"
RDU_KEYS = {"rdu_latency_cycles": 96, "rdu_queue_registers": 16, "rdu_result_entries": 4}
_DIR = tempfile.mkdtemp(prefix="generic_sched_")


def _machine(name, compiler=None, accel=None, vcix=None, target=None):
    """The tpuv6e machine file, copied with `compiler` keys (None: no `compiler:` change), another accelerator in
    its isa, more vcix keys, a `target`."""
    import yaml
    m = yaml.safe_load(open(_target.resolve("tpuv6e")))
    if compiler is not None:
        m["compiler"] = dict(m.get("compiler") or {}, **compiler)
    if accel is not None:
        m["isa"] = [accel if _target.is_accel(e) else e for e in m["isa"]]
    if vcix:
        m["vcix"] = dict(m["vcix"], **vcix)
    if target is not None:
        m["target"] = target
    path = os.path.join(_DIR, name + ".yml")
    yaml.safe_dump(m, open(path, "w"))
    return path


OFF = _machine("off", compiler={})
ON = _machine("on", compiler={"unit_scheduler": "generic"})
RDU = _machine("rdu", compiler={"unit_scheduler": "generic"}, accel="pytorchsim_tpurdu", vcix=RDU_KEYS, target="tpu")


def _compile(kernel, machine, to, tag):
    """(return code, workdir) of `kernel` compiled for `machine` up to stage `to`, every pass dumped."""
    wd = os.path.join(_DIR, tag)
    p = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pytorchsim-compile"), kernel,
                        "--workdir", wd, "--to", to], capture_output=True, text=True,
                       env=dict(os.environ, PYTORCHSIM_COMPILE_TARGET=machine, PYTORCHSIM_COMPILE_DUMP_PASSES="1",
                                PYTORCHSIM_COMPILE_IGNORE_EXPECT_IR="1"))
    return p.returncode, wd, p.stdout + p.stderr


def _read(wd, name):
    with open(os.path.join(wd, name)) as f:
        return f.read()


_BUILT = {}


def _built(machine, tag):
    if tag not in _BUILT:
        rc, wd, said = _compile(GEMM, machine, "binary", tag)
        assert rc == 0, said[-2000:]
        _BUILT[tag] = wd
    return _BUILT[tag]


def test_off_is_the_target_passes():
    """Unsaid, nothing of the scheduler shows in this tree's build: a machine file that states a `compiler:` mapping
    without the key builds the same assembly as the default machine, no fixed order, llc's schedulers on, the key out
    of the kernel object. (That the default build is main's is not a property one tree can test: the pull request
    compares the suite's results with main's.)"""
    default = _built(_target.resolve("tpuv6e"), "default")
    off = _built(OFF, "off")
    assert _read(default, "11-kernel.s") == _read(off, "11-kernel.s"), "the default and the key-less build differ"
    assert not module_states(os.path.join(off, "09-custom.mlir"), FIXED_ORDER)
    assert not module_states(os.path.join(off, "10-lowered.mlir"), FIXED_ORDER)
    assert not any(flag in _read(off, "stage.log") for flag in FIXED_ORDER_LLC)   # the llc command line, as logged
    said = json.load(open(os.path.join(off, "kernel.json")))["target"]
    assert "unit_scheduler" not in said.get("compiler", {}), said


def test_on_fixes_the_order():
    """On: the kernel compiles, its order is the scheduler's (FIXED_ORDER, llc's schedulers off), and the kernel
    object records the key."""
    on = _built(ON, "on")
    assert module_states(os.path.join(on, "10-lowered.mlir"), FIXED_ORDER)
    assert all(flag in _read(on, "stage.log") for flag in FIXED_ORDER_LLC)   # the llc command line, as logged
    said = json.load(open(os.path.join(on, "kernel.json")))["target"]
    assert said["compiler"]["unit_scheduler"] == "generic", said


def _before_the_schedule(tag):
    """The GEMM's IR as the scheduler takes it (the dump of the pass before schedule_mxu_stream), parsed."""
    rc, wd, said = _compile(GEMM, ON, "lower", tag)
    assert rc == 0, said[-2000:]
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    return ctx, ir.Module.parse(_read(os.path.join(wd, "09-passes"), LOWER_DUMP), ctx)


def _refused(ctx, module):
    """The scheduler's refusal of `module` (its message), or None when it schedules it."""
    os.environ["PYTORCHSIM_COMPILE_TARGET"] = ON
    from pytorchsim_triton_compiler.driver import machine
    with ctx, ir.Location.unknown():
        try:
            sms.run(module, subtarget=machine.subtarget(), unit_schedule={"cap": None, "models": []})
        except Refused as e:
            return str(e)
    return None


def _ops(module, name):
    out = []

    def visit(op):
        if op.name == name:
            out.append(op)
        return ir.WalkResult.ADVANCE
    module.operation.walk(visit)
    return out


def test_unbroken_stream_is_scheduled():
    ctx, module = _before_the_schedule("plain")
    assert _refused(ctx, module) is None


def test_pop_missing_is_refused():
    """The last MXU pop removed, its uses reading the pop before it: the unit is left holding rows at the exit."""
    ctx, module = _before_the_schedule("pop_missing")
    with ctx:
        pops = _ops(module, "pytorchsim_tpu.mxu.pop")
        last = pops[-1]
        twin = next(p for p in reversed(pops[:-1]) if p.results[0].type == last.results[0].type)
        last.results[0].replace_all_uses_with(twin.results[0])
        last.erase()
    why = _refused(ctx, module)
    assert why and "is left holding" in why, why


def test_prep_twice_is_refused():
    """The first vmatprep of the inputs issued twice in a row: the second waits for ever (mxu.hpp carried)."""
    ctx, module = _before_the_schedule("prep_twice")
    with ctx:
        prep = next(o for o in _ops(module, "pytorchsim_tpu.mxu.prep") if ir.BoolAttr(o.attributes["input"]).value)
        with prep.location, ir.InsertionPoint(prep):
            prep.clone()
    why = _refused(ctx, module)
    assert why and "still held" in why, why


def test_reduce_unit_kernels():
    """The example reduce unit, driven through the generic call: a softmax and a pop behind each group compile; a
    group's pop removed is refused at compile time (failure.json: refused, Reason.UNIT_SCHEDULE); more groups pushed
    in program order than the unit holds compile, placed so that the unit never holds more than its budget (the
    scheduler's verify walks the placed order through the declaration: an order past the budget is not built)."""
    for name, ok in (("rdu_softmax", True), ("rdu_inbudget", True), ("rdu_softmax_nopop", False),
                     ("rdu_overbudget", True), ("rdu_overbudget6", True), ("rdu_overbudget_loop", True)):
        rc, wd, said = _compile(os.path.join(KERNELS, name + ".py"), RDU, "lower", "rdu_" + name)
        if ok:
            assert rc == 0, (name, said[-2000:])
            assert module_states(os.path.join(wd, "10-lowered.mlir"), FIXED_ORDER), name
        else:
            got = (_failure.read(wd) or {}) if rc else {}
            assert got.get("kind") == _failure.REFUSED and got.get("reason") == Reason.UNIT_SCHEDULE.value, \
                (name, rc, got, said[-2000:])


CASES = [test_off_is_the_target_passes, test_on_fixes_the_order, test_unbroken_stream_is_scheduled,
         test_pop_missing_is_refused, test_prep_twice_is_refused, test_reduce_unit_kernels]

if __name__ == "__main__":
    failed = 0
    for case in CASES:
        try:
            case()
            print("PASS ", case.__name__)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL ", case.__name__, "--", type(e).__name__, e)
    sys.exit(1 if failed else 0)
