"""The generic unit scheduler (compiler.unit_scheduler: generic) in compiles: a machine file that states a
`compiler:` mapping without the key builds as the default machine does (no fixed order, llc's schedulers on, the key
out of the kernel object); on, a kernel compiles with its order fixed for llc; a stream broken on purpose -- a pop
removed, a vmatprep issued twice -- is refused at compile time (the scheduler's Refused, Reason.UNIT_SCHEDULE),
while its unbroken twin compiles; a reduce unit whose program order pushes past its budget compiles with an order
that keeps within it; sync and pure unit ops through the generic call compile, timed as their Steps say; and a push
stays behind the sync ops of its unit before it.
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


def _compile(kernel, machine, to, tag, **env):
    """(return code, workdir) of `kernel` compiled for `machine` up to stage `to`, every pass dumped."""
    wd = os.path.join(_DIR, tag)
    p = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "pytorchsim-compile"), kernel,
                        "--workdir", wd, "--to", to], capture_output=True, text=True,
                       env=dict(os.environ, PYTORCHSIM_COMPILE_TARGET=machine, PYTORCHSIM_COMPILE_DUMP_PASSES="1",
                                PYTORCHSIM_COMPILE_IGNORE_EXPECT_IR="1", **env))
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


SYNC_KERNELS = [os.path.join(ROOT, "tests", "cases", "mechanism", "vcix", k + ".py")
                for k in ("vcix_sfu_vsin", "vcix_sfu_vcos", "vcix_sfu_vexp_vsin_loop", "vcix_misc_lane_idx",
                          "vcix_misc_unpack_lo_i32")] + [os.path.join(KERNELS, "eup_sync_mixed.py")]


def test_sync_and_pure_ops_through_the_generic_call():
    """The special functions (sync ops of the EUP) and the misc unit's vlane_idx / unpack_lo (pure ops) by their
    instructions through the generic call, and sync ops beside the EUP's own pushes and pops: each compiles on with
    its order fixed. In every placed block (the scheduler's dump, DUMP_ENV) a sync op states its Step's timing --
    its result `delay` after its issue, the unit held for `interval`, more than nothing -- and the block's clock is
    the offline replica's (tools/sched_oracle/clock.py, which waits out a sync op's interval) over the same order:
    a sync op holds its unit for its interval, and the next op of the unit waits for it."""
    sys.path.insert(0, os.path.join(ROOT, "tools", "sched_oracle"))
    import clock
    for kernel in SYNC_KERNELS:
        name = os.path.basename(kernel)[:-3]
        dump = os.path.join(_DIR, "dump_" + name)
        rc, wd, said = _compile(kernel, ON, "lower", "sync_" + name, PYTORCHSIM_UNIT_SCHED_DUMP=dump)
        assert rc == 0, (name, said[-2000:])
        assert module_states(os.path.join(wd, "10-lowered.mlir"), FIXED_ORDER), name
        syncs = 0
        for f in sorted(os.listdir(dump)):
            d = clock.load(os.path.join(dump, f))
            for o in d["ops"]:
                if o["role"] and o["role"][1] == "sync":
                    syncs += 1
                    delay, interval = o["unit"]["sync"]
                    assert 0 < interval < delay, (name, f, o["unit"])
            got = clock.replay(d, d["order"])
            assert abs(got["est"] - d["est"]) < 1e-6 and abs(got["wait"] - d["wait"]) < 1e-6, (name, f, got, d["est"])
        assert syncs or "misc" in name, (name, "no sync op placed")


# Two SFU tanh of 8 registers each (sync ops of the EUP, the dialect's), back to back on one loaded value.
TWO_SYNC = """
module attributes {pytorchsim.widths = "{\\22lmul\\22: 8, \\22loop_lmul\\22: {}}", "ttg.global-access-any-layout", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @two_sync(%arg0: memref<*xf32>) {
    %c0 = arith.constant 0 : index
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<128x64xf32, 1>
    %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<128x64xf32, 1>
    %rc = memref.reinterpret_cast %arg0 to offset: [0], sizes: [8192], strides: [1] : memref<*xf32> to memref<8192xf32>
    "pytorchsim.transfer"(%rc, %c0, %alloc_1, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_stride = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<8192xf32>, index, memref<128x64xf32, 1>, index, index) -> ()
    %0 = affine.vector_load %alloc_1[%c0, %c0] : memref<128x64xf32, 1>, vector<64xf32>
    %1 = "pytorchsim_tpu.sfu.tanh"(%0) : (vector<64xf32>) -> vector<64xf32>
    %2 = "pytorchsim_tpu.sfu.tanh"(%0) : (vector<64xf32>) -> vector<64xf32>
    %3 = arith.addf %1, %2 : vector<64xf32>
    affine.vector_store %3, %alloc[%c0, %c0] : memref<128x64xf32, 1>, vector<64xf32>
    "pytorchsim.transfer"(%rc, %c0, %alloc, %c0, %c0) <{async = true, direction = #pytorchsim<direction store>, dram_arg = 0 : i64, dram_stride = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<8192xf32>, index, memref<128x64xf32, 1>, index, index) -> ()
    memref.dealloc %alloc : memref<128x64xf32, 1>
    memref.dealloc %alloc_1 : memref<128x64xf32, 1>
    return
  }
}
"""


def test_a_sync_op_holds_its_unit_for_its_interval():
    """TWO_SYNC: each tanh's Step holds the EUP for its group (8 registers, one a cycle: interval 8) and readies its
    result the line's latency later. The second issues no sooner than the first's interval after it, and the block's
    clock is the offline replica's over the same order (tools/sched_oracle/clock.py)."""
    sys.path.insert(0, os.path.join(ROOT, "tools", "sched_oracle"))
    import clock
    from pytorchsim_triton_compiler.targets.tpu.generic_sched.scheduler import DUMP_ENV
    dump = os.path.join(_DIR, "dump_two_sync")
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    module = ir.Module.parse(TWO_SYNC, ctx)
    os.environ[DUMP_ENV] = dump
    try:
        assert _refused(ctx, module) is None
    finally:
        del os.environ[DUMP_ENV]
    blocks = [clock.load(os.path.join(dump, f)) for f in sorted(os.listdir(dump))]
    d = next(b for b in blocks if any(o["role"] and o["role"][1] == "sync" for o in b["ops"]))
    sync = [i for i in d["order"] if d["ops"][i]["role"] and d["ops"][i]["role"][1] == "sync"]
    assert len(sync) == 2 and all(d["ops"][i]["unit"]["sync"][1] == 8 for i in sync), d["ops"]
    got = clock.replay(d, d["order"])
    assert got["start"][sync[1]] - got["start"][sync[0]] >= 8, got["start"]
    assert abs(got["est"] - d["est"]) < 1e-6, (got["est"], d["est"])


# Three EUP pushes of 8 registers around the generic call's vsin (sf.vc.v.iv 2, field 0: sync ops of the EUP, one a
# register, each reading a load): 16 registers pushed when the sync ops run in program order, as many as the output
# queue holds (tpu_sfu_queue_registers 16), the third push after them. The pops are behind an op of unknown effects
# (a barrier, as a loop is), so no pop of the block can free the unit before the sync ops are done.
SYNC_THEN_PUSH = """
module attributes {pytorchsim.widths = "{\\22lmul\\22: 8, \\22loop_lmul\\22: {}}", "ttg.global-access-any-layout", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @sync_then_push(%arg0: memref<*xf32>) {
    %c0 = arith.constant 0 : index
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<128x64xf32, 1>
    %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<128x64xf32, 1>
    %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<128x64xf32, 1>
    %rc = memref.reinterpret_cast %arg0 to offset: [0], sizes: [8192], strides: [1] : memref<*xf32> to memref<8192xf32>
    "pytorchsim.transfer"(%rc, %c0, %alloc_1, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_stride = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<8192xf32>, index, memref<128x64xf32, 1>, index, index) -> ()
    %0 = affine.vector_load %alloc_1[%c0, %c0] : memref<128x64xf32, 1>, vector<64xf32>
    "pytorchsim_tpu.eup.push"(%0) {pytorchsim_tpu.eup_function = "exp2"} : (vector<64xf32>) -> ()
    "pytorchsim_tpu.eup.push"(%0) {pytorchsim_tpu.eup_function = "exp2"} : (vector<64xf32>) -> ()
    "pytorchsim_extern.vcix"(%alloc_1, %alloc_0) <{form = "v.iv", imm = 0 : i64, layouts = [BLOCKED], opcode = 2 : i64, operandSegmentSizes = array<i32: 1, 1>, out_layout = BLOCKED}> : (memref<128x64xf32, 1>, memref<128x64xf32, 1>) -> ()
    "pytorchsim_tpu.eup.push"(%0) {pytorchsim_tpu.eup_function = "exp2"} : (vector<64xf32>) -> ()
    "test.unknown_effects"() : () -> ()
    %1 = "pytorchsim_tpu.eup.pop"() : () -> vector<64xf32>
    %2 = "pytorchsim_tpu.eup.pop"() : () -> vector<64xf32>
    %3 = "pytorchsim_tpu.eup.pop"() : () -> vector<64xf32>
    %4 = arith.addf %1, %2 : vector<64xf32>
    %5 = arith.addf %4, %3 : vector<64xf32>
    affine.vector_store %5, %alloc[%c0, %c0] : memref<128x64xf32, 1>, vector<64xf32>
    "pytorchsim.transfer"(%rc, %c0, %alloc, %c0, %c0) <{async = true, direction = #pytorchsim<direction store>, dram_arg = 0 : i64, dram_stride = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<8192xf32>, index, memref<128x64xf32, 1>, index, index) -> ()
    memref.dealloc %alloc : memref<128x64xf32, 1>
    memref.dealloc %alloc_0 : memref<128x64xf32, 1>
    memref.dealloc %alloc_1 : memref<128x64xf32, 1>
    return
  }
}
""".replace("BLOCKED", "#ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 128], warpsPerCTA = [1, 1], order = [1, 0]}>")


def test_a_push_stays_behind_the_sync_ops_before_it():
    """SYNC_THEN_PUSH schedules: the third push stays behind the sync ops (pulled ahead of them, it would leave 24
    registers pushed and not popped, which the special functions cannot run behind, with no pop to free them), and
    every sync op is placed (its Step's fault in the placed order would be refused or fail the block)."""
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    module = ir.Module.parse(SYNC_THEN_PUSH, ctx)
    assert _refused(ctx, module) is None
    with ctx:
        ops = [o for o in module.body.operations[0].regions[0].blocks[0].operations]
        names = [o.operation.name for o in ops]
        sync = [i for i, o in enumerate(ops) if o.operation.name == "vcix.v.iv"]
        push = [i for i, n in enumerate(names) if n == "pytorchsim_tpu.eup.push"]
    assert len(sync) == 8 and len(push) == 3, names
    assert push[2] > max(sync), names


CASES = [test_off_is_the_target_passes, test_on_fixes_the_order, test_unbroken_stream_is_scheduled,
         test_pop_missing_is_refused, test_prep_twice_is_refused, test_reduce_unit_kernels,
         test_sync_and_pure_ops_through_the_generic_call, test_a_sync_op_holds_its_unit_for_its_interval,
         test_a_push_stays_behind_the_sync_ops_before_it]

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
