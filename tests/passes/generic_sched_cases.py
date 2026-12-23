"""The generic unit scheduler (compiler.unit_scheduler: generic) in compiles: a machine file that states a
`compiler:` mapping without the key builds as the default machine does (no fixed order, llc's schedulers on, the key
out of the kernel object); on, a kernel compiles with its order fixed for llc; a stream broken on purpose -- a pop
removed, a vmatprep issued twice -- is refused at compile time (the scheduler's Refused, Reason.UNIT_SCHEDULE),
while its unbroken twin compiles; a reduce unit whose program order pushes past its budget compiles with an order
that keeps within it; sync and pure unit ops through the generic call compile, timed as their Steps say; a push
stays behind the sync ops of its unit before it; a unit op no declaration names is opaque -- kept in program order
against unit ops with state, memory and other opaque ops, its block unbounded, its loop not retimed, listed in the
log -- and a kernel the scheduler refused for one compiles; the MXU driven by the generic call alone is the MXU's;
and an op that clashes with a declaration is still refused.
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


def _machine(name, compiler=None, accel=None, cp=None, target=None, base="tpuv6e", issue=False):
    """The `base` machine file (tpuv6e), copied with `compiler` keys (None: no `compiler:` change), another
    accelerator in its isa, more keys of its coprocessor block, a `target`. Unless `issue`, without the gem5 block's
    core issue (vpu_issue_width, vpu_lsq_request_entries): the scheduler then runs on the fixed-cost clock, the one
    the offline replica (tools/sched_oracle/clock.py) replays -- it refuses a dump of the in-order issue clock."""
    import yaml
    m = yaml.safe_load(open(_target.resolve(base)))
    if not issue:
        for key in (_target.GEM5_ISSUE_WIDTH_KEY, _target.GEM5_LSQ_REQUESTS_KEY):
            (m.get("gem5") or {}).pop(key, None)
    if compiler is not None:
        m["compiler"] = dict(m.get("compiler") or {}, **compiler)
    if accel is not None:
        m["isa"] = [accel if _target.is_accel(e) else e for e in m["isa"]]
    if cp:
        m["coprocessor"] = dict(m["coprocessor"], **cp)
    if target is not None:
        m["target"] = target
    path = os.path.join(_DIR, name + ".yml")
    yaml.safe_dump(m, open(path, "w"))
    return path


OFF = _machine("off", compiler={})
ON = _machine("on", compiler={"unit_scheduler": "generic"})
RDU = _machine("rdu", compiler={"unit_scheduler": "generic"}, accel="pytorchsim_tpurdu", cp=RDU_KEYS, target="tpu")
# the tpuv3 machine (its own file): only the misc unit's declaration names pytorchsim_tpuv3
V3 = _machine("v3", compiler={"unit_scheduler": "generic"}, base="tpuv3")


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


def _refused(ctx, module, report=None, **kw):
    """The scheduler's refusal of `module` on ON (its message), or None when it schedules it; `report` (a dict) gets
    the run's record (its "models"); `kw` what the compile hands the pass (noalias_args)."""
    os.environ["PYTORCHSIM_COMPILE_TARGET"] = ON
    from pytorchsim_triton_compiler.driver import machine
    report = report if report is not None else {}
    report.update({"cap": None, "models": []})
    with ctx, ir.Location.unknown():
        try:
            sms.run(module, subtarget=machine.subtarget(), unit_schedule=report, **kw)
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


# An undeclared instruction (the generic call's sf.vc.v.iv 2, field 5: no unit of tpuv6e takes that field) between
# two EUP pushes, a pure misc op (vlane_idx, sf.vc.v.i 0) before and after it, a value op (mulf) beside it, loads and
# stores around it; after the second push another undeclared one (field 6), and a loop (two trips, no unit op the
# run declares: not unrolled) that holds the field-5 one, before the pops. Tiles of one register a lane (128x8 f32),
# so each generic call is one instruction in the block.
OPAQUE_MIX = """
module attributes {pytorchsim.widths = "{\\22lmul\\22: 8, \\22loop_lmul\\22: {}}", "ttg.global-access-any-layout", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @opaque_mix(%arg0: memref<*xf32>, %arg1: memref<*xf32>) {
    %c0 = arith.constant 0 : index
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<128x64xf32, 1>
    %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<128x64xf32, 1>
    %t_in = memref.alloc() {alignment = 64 : i64} : memref<128x8xf32, 1>
    %t_out = memref.alloc() {alignment = 64 : i64} : memref<128x8xf32, 1>
    %t_idx = memref.alloc() {alignment = 64 : i64} : memref<128x8xi32, 1>
    %t_out2 = memref.alloc() {alignment = 64 : i64} : memref<128x8xf32, 1>
    %t_out3 = memref.alloc() {alignment = 64 : i64} : memref<128x8xf32, 1>
    %rc = memref.reinterpret_cast %arg0 to offset: [0], sizes: [8192], strides: [1] : memref<*xf32> to memref<8192xf32>
    %rc1 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [1024], strides: [1] : memref<*xf32> to memref<1024xf32>
    "pytorchsim.transfer"(%rc, %c0, %alloc_1, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_stride = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<8192xf32>, index, memref<128x64xf32, 1>, index, index) -> ()
    "pytorchsim.transfer"(%rc1, %c0, %t_in, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 1 : i64, dram_stride = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<1024xf32>, index, memref<128x8xf32, 1>, index, index) -> ()
    %0 = affine.vector_load %alloc_1[%c0, %c0] : memref<128x64xf32, 1>, vector<64xf32>
    "pytorchsim_tpu.eup.push"(%0) {pytorchsim_tpu.eup_function = "exp2"} : (vector<64xf32>) -> ()
    "pytorchsim_extern.vcix"(%t_idx) <{form = "v.i", imm = 0 : i64, layouts = [], opcode = 0 : i64, operandSegmentSizes = array<i32: 0, 1>, out_layout = BLOCKED}> : (memref<128x8xi32, 1>) -> ()
    %a = arith.mulf %0, %0 : vector<64xf32>
    "pytorchsim_extern.vcix"(%t_in, %t_out) <{form = "v.iv", imm = 5 : i64, layouts = [BLOCKED], opcode = 2 : i64, operandSegmentSizes = array<i32: 1, 1>, out_layout = BLOCKED}> : (memref<128x8xf32, 1>, memref<128x8xf32, 1>) -> ()
    "pytorchsim_tpu.eup.push"(%0) {pytorchsim_tpu.eup_function = "exp2"} : (vector<64xf32>) -> ()
    "pytorchsim_extern.vcix"(%t_in, %t_out2) <{form = "v.iv", imm = 6 : i64, layouts = [BLOCKED], opcode = 2 : i64, operandSegmentSizes = array<i32: 1, 1>, out_layout = BLOCKED}> : (memref<128x8xf32, 1>, memref<128x8xf32, 1>) -> ()
    "pytorchsim_extern.vcix"(%t_idx) <{form = "v.i", imm = 0 : i64, layouts = [], opcode = 0 : i64, operandSegmentSizes = array<i32: 0, 1>, out_layout = BLOCKED}> : (memref<128x8xi32, 1>) -> ()
    affine.for %i = 0 to 2 {
      "pytorchsim_extern.vcix"(%t_in, %t_out3) <{form = "v.iv", imm = 5 : i64, layouts = [BLOCKED], opcode = 2 : i64, operandSegmentSizes = array<i32: 1, 1>, out_layout = BLOCKED}> : (memref<128x8xf32, 1>, memref<128x8xf32, 1>) -> ()
    }
    %1 = "pytorchsim_tpu.eup.pop"() : () -> vector<64xf32>
    %2 = "pytorchsim_tpu.eup.pop"() : () -> vector<64xf32>
    %3 = arith.addf %1, %2 : vector<64xf32>
    %4 = arith.addf %3, %a : vector<64xf32>
    affine.vector_store %4, %alloc[%c0, %c0] : memref<128x64xf32, 1>, vector<64xf32>
    "pytorchsim.transfer"(%rc, %c0, %alloc, %c0, %c0) <{async = true, direction = #pytorchsim<direction store>, dram_arg = 0 : i64, dram_stride = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<8192xf32>, index, memref<128x64xf32, 1>, index, index) -> ()
    "pytorchsim.transfer"(%rc1, %c0, %t_out, %c0, %c0) <{async = true, direction = #pytorchsim<direction store>, dram_arg = 1 : i64, dram_stride = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<1024xf32>, index, memref<128x8xf32, 1>, index, index) -> ()
    memref.dealloc %alloc : memref<128x64xf32, 1>
    memref.dealloc %alloc_1 : memref<128x64xf32, 1>
    memref.dealloc %t_in : memref<128x8xf32, 1>
    memref.dealloc %t_out : memref<128x8xf32, 1>
    memref.dealloc %t_idx : memref<128x8xi32, 1>
    memref.dealloc %t_out2 : memref<128x8xf32, 1>
    memref.dealloc %t_out3 : memref<128x8xf32, 1>
    return
  }
}
""".replace("BLOCKED", "#ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 128], warpsPerCTA = [1, 1], order = [1, 0]}>")
OPAQUE_KEY, OPAQUE_KEY2 = "vcix.v.iv#2{imm=5}", "vcix.v.iv#2{imm=6}"


def _placed(text, dump, **kw):
    """`text` scheduled on ON with every block dumped to `dump`: (report, the dumped blocks)."""
    sys.path.insert(0, os.path.join(ROOT, "tools", "sched_oracle"))
    import clock
    from pytorchsim_triton_compiler.targets.tpu.generic_sched.scheduler import DUMP_ENV
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    module = ir.Module.parse(text, ctx)
    report = {}
    os.environ[DUMP_ENV] = dump
    try:
        why = _refused(ctx, module, report, **kw)
    finally:
        del os.environ[DUMP_ENV]
    assert why is None, why
    return report, [clock.load(os.path.join(dump, f)) for f in sorted(os.listdir(dump))]


def _ordered(ops):
    """ordered(i, j): whether the dump's dependency graph (each op's preds) keeps ops i and j in program order -- a
    path from the earlier to the later -- which any placement then keeps, whatever it ranks."""
    anc = {}

    def ancestors(i):
        if i not in anc:
            got, todo = set(), list(ops[i]["preds"])
            while todo:
                k = todo.pop()
                if k not in got:
                    got.add(k)
                    todo.extend(ops[k]["preds"])
            anc[i] = got
        return anc[i]
    return lambda i, j: (i in ancestors(j)) if i < j else (j in ancestors(i))


def test_an_undeclared_instruction_is_opaque():
    """OPAQUE_MIX schedules (it was refused: no unit declares sf.vc.v.iv 2 fields 5 and 6). In the placed block's
    dependency graph (not only in the order one placement happened to take) each opaque op, and the loop that holds
    one, is kept in program order against every EUP push and pop, every op that touches memory (loads, stores,
    transfers) and each other; the value op beside the first (mulf) is bound to it by no edge either way. The run's
    model lists them (instruction, count, before unrolling), the block report counts the ops that hold one, the dump
    marks them, the clock replica replays the block as placed (an opaque op at an ordinary op's cost, as the
    scheduler ranks), and the bounds and the CP oracle give no bound for that block (and one for a block without
    an opaque op)."""
    sys.path.insert(0, os.path.join(ROOT, "tools", "sched_oracle"))
    import bounds
    import clock
    import cpsolve
    report, blocks = _placed(OPAQUE_MIX, os.path.join(_DIR, "dump_opaque_mix"))
    model = report["models"][-1]
    assert model["opaque"] == [{"op": OPAQUE_KEY, "encoding": OPAQUE_KEY, "count": 2},
                               {"op": OPAQUE_KEY2, "encoding": OPAQUE_KEY2, "count": 1}], model["opaque"]
    # the function's block (the loop's body, the field-5 call alone, is a block of its own)
    d = next(b for b in blocks if any(o["opaque"] and o["name"] == "affine.for" for o in b["ops"]))
    ops, pos = d["ops"], {i: k for k, i in enumerate(d["order"])}
    opaque = [i for i, o in enumerate(ops) if o["opaque"]]
    names = sorted(ops[i]["name"] for i in opaque)
    assert names == ["affine.for", "vcix.v.iv", "vcix.v.iv"], names
    assert sorted(b_["opaque_ops"] for b_ in model["blocks"] if b_["opaque_ops"]) == [1, 3], model["blocks"]
    units = [i for i, o in enumerate(ops) if o["role"]]
    memory = [i for i, o in enumerate(ops) if o["kind"] in ("access", "barrier", "opaque") or o["load"]
              or o["name"] in ("pytorchsim.transfer", "affine.vector_load", "affine.vector_store")]
    assert len(units) == 4 and len(memory) >= 8, (units, memory)
    ordered = _ordered(ops)
    for i in opaque:
        for j in set(units + memory + opaque) - {i}:
            assert ordered(i, j), ("no edge keeps program order", ops[i]["name"], i, ops[j]["name"], j)
            assert (j < i) == (pos[j] < pos[i]), ("program order broken", ops[i]["name"], i, ops[j]["name"], j)
    mul = [i for i, o in enumerate(ops) if o["name"] == "arith.mulf"]
    first = min(i for i in opaque if ops[i]["name"] == "vcix.v.iv")
    assert len(mul) == 1 and mul[0] not in ops[first]["preds"] and first not in ops[mul[0]]["preds"], mul
    got = clock.replay(d, d["order"])
    assert abs(got["est"] - d["est"]) < 1e-6, (got["est"], d["est"])
    b = bounds.bounds(d)
    assert b["cpath"] is None and "opaque" in b["no_bound"], b
    assert cpsolve.build_and_solve(d, d["vector_registers"], 1)["status"] == "NO_BOUND"
    plain = [x for x in blocks if not any(o["opaque"] for o in x["ops"])]
    assert all(bounds.bounds(x)["cpath"] is not None for x in plain)


# A loop of four trips that pushes a loaded vector to the EUP, pops it and stores it -- with the generic call's
# undeclared sf.vc.v.iv 2 field 5 between push and pop (OPAQUE), or without it.
LOOP = """
module attributes {pytorchsim.widths = "{\\22lmul\\22: 8, \\22loop_lmul\\22: {}}", "ttg.global-access-any-layout", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @opaque_loop(%arg0: memref<*xf32>) {
    %c0 = arith.constant 0 : index
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<128x64xf32, 1>
    %alloc_1 = memref.alloc() {alignment = 64 : i64} : memref<128x64xf32, 1>
    %t_in = memref.alloc() {alignment = 64 : i64} : memref<128x8xf32, 1>
    %t_out = memref.alloc() {alignment = 64 : i64} : memref<128x8xf32, 1>
    %rc = memref.reinterpret_cast %arg0 to offset: [0], sizes: [8192], strides: [1] : memref<*xf32> to memref<8192xf32>
    "pytorchsim.transfer"(%rc, %c0, %alloc_1, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_stride = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<8192xf32>, index, memref<128x64xf32, 1>, index, index) -> ()
    affine.for %i = 0 to 4 {
      %0 = affine.vector_load %alloc_1[%i, %c0] : memref<128x64xf32, 1>, vector<64xf32>
      "pytorchsim_tpu.eup.push"(%0) {pytorchsim_tpu.eup_function = "exp2"} : (vector<64xf32>) -> ()
OPAQUE
      %1 = "pytorchsim_tpu.eup.pop"() : () -> vector<64xf32>
      affine.vector_store %1, %alloc[%i, %c0] : memref<128x64xf32, 1>, vector<64xf32>
    }
    "pytorchsim.transfer"(%rc, %c0, %alloc, %c0, %c0) <{async = true, direction = #pytorchsim<direction store>, dram_arg = 0 : i64, dram_stride = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<8192xf32>, index, memref<128x64xf32, 1>, index, index) -> ()
    memref.dealloc %alloc : memref<128x64xf32, 1>
    memref.dealloc %alloc_1 : memref<128x64xf32, 1>
    memref.dealloc %t_in : memref<128x8xf32, 1>
    memref.dealloc %t_out : memref<128x8xf32, 1>
    return
  }
}
"""
LOOP_OPAQUE = ('      "pytorchsim_extern.vcix"(%t_in, %t_out) <{form = "v.iv", imm = 5 : i64, layouts = [BLOCKED], opcode = 2 : '
               'i64, operandSegmentSizes = array<i32: 1, 1>, out_layout = BLOCKED}> : (memref<128x8xf32, 1>, '
               'memref<128x8xf32, 1>) -> ()').replace(
    "BLOCKED", "#ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 128], warpsPerCTA = [1, 1], order = [1, 0]}>")


def _loop_outcomes(opaque):
    """LOOP (with the opaque call or without) through the scheduler's pipelining and carrying, as Sched.run calls
    them: what each did to the loop (Sched.piped)."""
    from pytorchsim_triton_compiler.targets.tpu.generic_sched import scheduler
    from pytorchsim_triton_compiler.passes.conversion import pytorchsim_extern_to_vcix as ext
    os.environ["PYTORCHSIM_COMPILE_TARGET"] = ON
    from pytorchsim_triton_compiler.driver import machine
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    module = ir.Module.parse(LOOP.replace("OPAQUE", LOOP_OPAQUE if opaque else ""), ctx)
    with ctx, ir.Location.unknown():
        sub = machine.subtarget()
        scheduler.load_units(scheduler.machine_units(sub.accel))
        s = scheduler.Sched(sub, {"cap": None, "models": []})
        scheduler.lower_generic_calls(ext, module, {"subtarget": sub})
        s.pipeline_all(module)
        s.carry_all(module)
    return list(s.piped)


def test_a_loop_with_an_opaque_op_is_not_retimed():
    """LOOP, an affine.for that drives the EUP, with an opaque op in its body: pipelining and carrying both leave it
    as it was, and each says the opaque op is why (Sched.transform, before any plan of either looks at the loop).
    Its twin without the opaque op is not left alone for that reason."""
    got = _loop_outcomes(True)
    assert len(got) == 2 and not any(o.applied for o in got), got
    assert got[0].startswith("skip: ") and got[1].startswith("carry skip: "), got
    assert all("opaque" in o and OPAQUE_KEY in o for o in got), got
    assert not any("opaque" in o for o in _loop_outcomes(False))


def test_the_mxu_through_the_generic_call_is_declared():
    """mxu_generic_gemm drives the MXU by its instructions through the generic call alone (sf.vc.iv 0 / 1 / 2, sf.vc.v.i
    2): it compiles on with its order fixed, no op of it opaque, every one of them the MXU's push or pop in the placed
    blocks (the MXU's declaration names them: units/mxu.py). It was refused as a clash while the declaration named
    the dialect's ops only."""
    dump = os.path.join(_DIR, "dump_mxu_generic_gemm")
    rc, wd, said = _compile(os.path.join(KERNELS, "mxu_generic_gemm.py"), ON, "lower", "mxu_generic_gemm",
                            PYTORCHSIM_UNIT_SCHED_DUMP=dump)
    assert rc == 0, said[-2000:]
    assert module_states(os.path.join(wd, "10-lowered.mlir"), FIXED_ORDER)
    assert "unit scheduler: opaque" not in _read(wd, "stage.log")
    sys.path.insert(0, os.path.join(ROOT, "tools", "sched_oracle"))
    import clock
    roles = {}
    for f in sorted(os.listdir(dump)):
        for o in clock.load(os.path.join(dump, f))["ops"]:
            if o["name"] in ("vcix.iv", "vcix.v.i"):
                roles[tuple(o["role"] or ())] = roles.get(tuple(o["role"] or ()), 0) + 1
    assert set(roles) == {("mxu", "push"), ("mxu", "pop")}, roles


def test_the_xlu_on_a_machine_without_it_is_a_clash():
    """xlu_row_sum (tl.sum across the lanes: the XLU's ops) compiles on tpuv6e, whose XLU is declared. On a
    machine whose model has the reduce unit in the XLU's place (pytorchsim_tpurdu) the XLU's ops would be written
    as instructions the reduce unit occupies: refused at compile time as a clash (failure.json: refused,
    Reason.UNIT_SCHEDULE), not taken as opaque."""
    kernel = os.path.join(KERNELS, "xlu_row_sum.py")
    rc, wd, said = _compile(kernel, ON, "lower", "xlu_row_sum_on")
    assert rc == 0, said[-2000:]
    assert "pytorchsim_tpu.xlu." in _read(os.path.join(wd, "09-passes"), LOWER_DUMP)
    rc, wd, said = _compile(kernel, RDU, "lower", "xlu_row_sum_rdu")
    got = (_failure.read(wd) or {}) if rc else {}
    assert got.get("kind") == _failure.REFUSED and got.get("reason") == Reason.UNIT_SCHEDULE.value, \
        (rc, got, said[-2000:])
    assert "clash" in said and "pytorchsim_tpu.xlu." in said and "'rdu'" in said, said[-2000:]


def test_kernels_with_opaque_ops_compile():
    """Kernels the scheduler refused for an undeclared unit op compile to a binary, their order fixed, and the
    compile log names the opaque ops: opaque_call (sf.vc.v.iv 2 field 5 on tpuv6e, beside the EUP), and the SFU's
    vsin by the generic call (sf.vc.v.iv 2 field 0) on tpuv3, whose machine has no declaration of the EUP."""
    for kernel, machine_file, key in ((os.path.join(KERNELS, "opaque_call.py"), ON, OPAQUE_KEY),
                                      (SYNC_KERNELS[0], V3, "vcix.v.iv#2{imm=0}")):
        name = os.path.basename(kernel)[:-3]
        rc, wd, said = _compile(kernel, machine_file, "binary", "opaque_" + name)
        assert rc == 0, (name, said[-2000:])
        assert module_states(os.path.join(wd, "10-lowered.mlir"), FIXED_ORDER), name
        log = [line for line in _read(wd, "stage.log").splitlines() if "unit scheduler: opaque" in line]
        assert log and key in log[-1], (name, log)


# A kept loop of one trip (it drives no unit: q * scale) between a load of %arg0 and a store to %arg1, then a second
# load of %arg0 and an EUP push and pop of what it brought.
KEPT = """
module attributes {pytorchsim.widths = "{\\22lmul\\22: 8, \\22loop_lmul\\22: {}}", "ttg.global-access-any-layout", "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "pytorchsim:0", "ttg.threads-per-warp" = 128 : i32} {
  func.func @kept_loop(%arg0: memref<*xf32>, %n: i32, %arg1: memref<*xf32>) {
    %c0 = arith.constant 0 : index
    %cst = arith.constant 2.0 : f32
    %a = memref.alloc() {alignment = 64 : i64} : memref<128x64xf32, 1>
    %b = memref.alloc() {alignment = 64 : i64} : memref<128x64xf32, 1>
    %c = memref.alloc() {alignment = 64 : i64} : memref<128x64xf32, 1>
    %e = memref.alloc() {alignment = 64 : i64} : memref<128x64xf32, 1>
    %r0 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [8192], strides: [1] : memref<*xf32> to memref<8192xf32>
    %r1 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [8192], strides: [1] : memref<*xf32> to memref<8192xf32>
    "pytorchsim.transfer"(%r0, %c0, %a, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_stride = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<8192xf32>, index, memref<128x64xf32, 1>, index, index) -> ()
    affine.for %i = 0 to 1 {
      %0 = affine.vector_load %a[%i, %c0] : memref<128x64xf32, 1>, vector<64xf32>
      %s = vector.broadcast %cst : f32 to vector<64xf32>
      %1 = arith.mulf %0, %s : vector<64xf32>
      affine.vector_store %1, %b[%i, %c0] : memref<128x64xf32, 1>, vector<64xf32>
    }
    "pytorchsim.transfer"(%r1, %c0, %b, %c0, %c0) <{async = true, direction = #pytorchsim<direction store>, dram_arg = 1 : i64, dram_stride = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<8192xf32>, index, memref<128x64xf32, 1>, index, index) -> ()
    "pytorchsim.transfer"(%r0, %c0, %c, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64, dram_stride = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<8192xf32>, index, memref<128x64xf32, 1>, index, index) -> ()
    %2 = affine.vector_load %c[%c0, %c0] : memref<128x64xf32, 1>, vector<64xf32>
    "pytorchsim_tpu.eup.push"(%2) {pytorchsim_tpu.eup_function = "exp2"} : (vector<64xf32>) -> ()
    %3 = "pytorchsim_tpu.eup.pop"() : () -> vector<64xf32>
    affine.vector_store %3, %e[%c0, %c0] : memref<128x64xf32, 1>, vector<64xf32>
    memref.dealloc %a : memref<128x64xf32, 1>
    memref.dealloc %b : memref<128x64xf32, 1>
    memref.dealloc %c : memref<128x64xf32, 1>
    memref.dealloc %e : memref<128x64xf32, 1>
    return
  }
}
"""


def test_a_kept_loop_is_its_accesses_and_noalias_arguments_are_apart():
    """KEPT: the loop the unrolling keeps (it drives no unit) is no barrier in the placed block's dependency graph but
    the access of what its body touches (Sched.region_access): it stays behind the load that fills what it reads and
    ahead of the store of what it writes, and no edge of its own holds the second load or the EUP push behind it. The store to %arg1 and the second load of %arg0 are kept in program order while the kernel declares nothing
    (two arguments may be one memory: Sched.may_alias), and not when it declares the tensors noalias (noalias_args,
    the tensor numbering: %n is no tensor). A gather that reads its offsets from a buffer the loop writes stays behind
    it. The same loop with an op of undeclared effects in it stays a barrier."""
    def graph(text, tag, **kw):
        _, blocks = _placed(text, os.path.join(_DIR, tag), **kw)
        d = next(b for b in blocks if any(o["name"] == "affine.for" for o in b["ops"]))
        ops = d["ops"]
        at = {}
        for i, o in enumerate(ops):
            at.setdefault(o["name"], []).append(i)
        return ops, at, _ordered(ops)
    for noalias in ((), (0, 1)):
        ops, at, ordered = graph(KEPT, "dump_kept_%d" % len(noalias), noalias_args=noalias)
        (loop,), (load_a, store_b, load_c) = at["affine.for"], at["pytorchsim.transfer"]
        push = at["pytorchsim_tpu.eup.push"][0]
        assert ops[loop]["kind"] == "access", ops[loop]["kind"]
        assert load_a in ops[loop]["preds"] and loop in ops[store_b]["preds"], (ops[loop], ops[store_b])
        assert loop not in ops[load_c]["preds"] and loop not in ops[push]["preds"], (ops[load_c], ops[push])
        assert ordered(store_b, load_c) == (not noalias), (noalias, ops[load_c]["preds"])
        if noalias:   # undeclared, the store holds the second load (and so the push) behind the loop through it
            assert not ordered(loop, load_c) and not ordered(loop, push), "the kept loop holds what it does not touch"
    # the second load a gather whose offsets the loop writes (the transfer's sixth operand, a buffer the tables do
    # not name: read as the op states it, Sched.also): it stays behind the loop
    text = KEPT.replace("    %e = memref.alloc()", "    %ix = memref.alloc() {alignment = 64 : i64} : memref<128x64xi32, 1>\n    %e = memref.alloc()").replace(
        "      affine.vector_store %1, %b[%i, %c0] : memref<128x64xf32, 1>, vector<64xf32>\n",
        "      affine.vector_store %1, %b[%i, %c0] : memref<128x64xf32, 1>, vector<64xf32>\n"
        "      %x = arith.fptosi %1 : vector<64xf32> to vector<64xi32>\n"
        "      affine.vector_store %x, %ix[%i, %c0] : memref<128x64xi32, 1>, vector<64xi32>\n").replace(
        '"pytorchsim.transfer"(%r0, %c0, %c, %c0, %c0) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : i64, '
        'dram_stride = [1, 128], operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0, 0, 0, 0>}> : (memref<8192xf32>, index, '
        'memref<128x64xf32, 1>, index, index) -> ()',
        '"pytorchsim.transfer"(%r0, %c0, %c, %c0, %c0, %ix) <{async = true, direction = #pytorchsim<direction load>, dram_arg = 0 : '
        'i64, dram_stride = [0, 0], offset_stride = 1 : i64, operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 1, 0, 0, 0, 0>}> : '
        '(memref<8192xf32>, index, memref<128x64xf32, 1>, index, index, memref<128x64xi32, 1>) -> ()')
    assert text.count("%ix") == 3, text
    ops, at, ordered = graph(text, "dump_kept_gather", noalias_args=(0, 1))
    loop, load_c = at["affine.for"][0], at["pytorchsim.transfer"][2]
    assert ops[loop]["kind"] == "access" and loop in ops[load_c]["preds"], ops[load_c]
    # an op of undeclared effects in the body (an alloc): the loop is a barrier, as before
    text = KEPT.replace("      %s = vector.broadcast",
                        "      %t = memref.alloc() : memref<8xf32, 1>\n      %s = vector.broadcast")
    ops, at, ordered = graph(text, "dump_kept_barrier", noalias_args=(0, 1))
    loop, load_c = at["affine.for"][0], at["pytorchsim.transfer"][2]
    assert ops[loop]["kind"] == "barrier" and ordered(loop, load_c), ops[loop]["kind"]


def test_noalias_is_checked_at_launch():
    """KernelSpec.noalias: distinct indices into args; the values wrapper of a kernel that declares it refuses (exit 3)
    a placement that lays a declared tensor over another, one check per pair; the cycle wrapper (gem5's) and the
    wrapper of a kernel that declares none get no check (they are as they were)."""
    from pytorchsim_triton_compiler.contract.kernel_spec import load_spec, KernelSpec
    from pytorchsim_triton_compiler.codegen import wrapper
    spec = load_spec(os.path.join(KERNELS, "sau_attn.py"))
    assert spec.noalias == (0, 1, 2, 3), spec.noalias
    got = wrapper._noalias_check(spec)
    assert len(got) == 6 and all("exit(3)" in line for line in got), got
    os.environ["PYTORCHSIM_COMPILE_TARGET"] = ON
    from pytorchsim_triton_compiler.driver import machine
    sub = machine.subtarget()
    assert "declared noalias" in wrapper.generate(spec, sub)
    assert "declared noalias" not in wrapper.generate(spec, sub, single_program=True)
    spec.noalias = ()
    assert wrapper._noalias_check(spec) == []
    try:
        KernelSpec(**dict(spec.__dict__, noalias=(0, 0)))
    except ValueError as e:
        assert "noalias" in str(e), e
    else:
        raise AssertionError("noalias (0, 0) was taken")


CASES = [test_off_is_the_target_passes, test_on_fixes_the_order, test_unbroken_stream_is_scheduled,
         test_pop_missing_is_refused, test_prep_twice_is_refused, test_reduce_unit_kernels,
         test_sync_and_pure_ops_through_the_generic_call, test_a_sync_op_holds_its_unit_for_its_interval,
         test_a_push_stays_behind_the_sync_ops_before_it, test_an_undeclared_instruction_is_opaque,
         test_a_loop_with_an_opaque_op_is_not_retimed, test_the_mxu_through_the_generic_call_is_declared,
         test_the_xlu_on_a_machine_without_it_is_a_clash, test_kernels_with_opaque_ops_compile,
         test_a_kept_loop_is_its_accesses_and_noalias_arguments_are_apart, test_noalias_is_checked_at_launch]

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
