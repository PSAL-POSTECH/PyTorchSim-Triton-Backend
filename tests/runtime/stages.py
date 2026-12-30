"""The stages that run what the compiler built: qemu runs the kernel object and verify checks
what it computed; prepare-togsim makes the records TOGSim reads from the raw ones; togcheck records the TOG
and checks it (--tog); timing runs gem5 and TOGSim (--timing).

Registered onto the compiler's pipeline by this package's __init__. They live
here and not in it because this repository's suite is the only caller that runs
a compiled program -- the compiler produces one.
"""
import os

from pytorchsim_triton_compiler.pipeline.codegen import codegen
from pytorchsim_triton_compiler.contract import kernel_object
from pytorchsim_triton_compiler.contract.kernel_spec import is_read
from pytorchsim_triton_compiler.pipeline import timer
from pytorchsim_triton_compiler.contract.stage_error import StageError
from pytorchsim_triton_compiler.pipeline.stage import run_tool

from . import device, verify
from .device import as_compiled


class _Run:
    """What qemu hands verify: the reference inputs and where each tensor's .raw is. The
    compiler's Ctx knows nothing of either -- it builds the program, and this suite runs it."""

    def __init__(self, workdir):
        self.runtime_dir = os.path.join(workdir, "runtime")
        self.inputs = None
        self.raw_paths = {}


def _run(ctx):
    if not hasattr(ctx, "run"):
        ctx.run = _Run(ctx.workdir)
    return ctx.run


# --------------------------------------------------------------------------
# qemu -- run the kernel object on QEMU
# --------------------------------------------------------------------------
def stage_qemu(ctx):
    """Hand the compiled object to a device, having written its tensors first.

    BUILDING THE TENSORS IS NOT RUNNING THE KERNEL, and on a small kernel it is
    the larger half -- this is where torch is imported. Charging it to the
    device reads as the simulator being slow before it has started.
    """
    run = _run(ctx)
    runtime = run.runtime_dir
    os.makedirs(runtime, exist_ok=True)

    with timer.PROF.step("materialise_inputs"):
        _materialise_inputs(ctx, run)

    manifest = kernel_object.read(ctx.workdir)
    kernel_object.refuse_if_it_disagrees(manifest, ctx.spec)

    req = device.Launch(
        obj_dir=ctx.workdir,
        manifest=manifest,
        runtime_dir=runtime,
        raw_paths=run.raw_paths,
        log=ctx.log,
        run=lambda stage, cmd, **kw: run_tool(ctx, stage, cmd, **kw),
        step=timer.PROF.step,
        error=lambda message, **kw: StageError("qemu", message, **kw))

    device.get(ctx.spec.extra.get("device", codegen().LAUNCHER.rsplit(".", 1)[-1])).launch(req)
    ctx.log("[qemu] qemu finished")
    return runtime



def _materialise_inputs(ctx, run):
    """Generate the reference inputs once and write every tensor as .raw."""
    import numpy as np
    import torch

    if run.inputs is None:
        run.inputs = ctx.spec.make_inputs(torch, seed=0)

    for arg in ctx.spec.args:
        p = os.path.join(run.runtime_dir, f"{arg.name}.raw")
        run.raw_paths[arg.name] = p
        if is_read(arg):
            t = run.inputs[arg.name].contiguous().cpu()
            # BITS, NOT A CAST, for a dtype numpy does not have.
            t = (t.view(torch.uint16) if arg.dtype == "bfloat16"
                 else t.view(torch.uint8) if arg.dtype in FP8_DTYPES else t)
            t.numpy().astype(_np_dtype(arg.dtype)).tofile(p)
        else:
            np.zeros(arg.numel, dtype=_np_dtype(arg.dtype)).tofile(p)
    _write_placement(ctx, run)
    ctx.log(f"[qemu] inputs written to {run.runtime_dir}")


def _write_placement(ctx, run):
    """The spec's extra["placement"], {arg: DRAM address}, as the launch's TENSOR_ADDRS_FILE; without one, no
    such file, a stale one removed, and the wrapper lays the tensors out from 0."""
    path = os.path.join(run.runtime_dir, kernel_object.TENSOR_ADDRS_FILE)
    given = ctx.spec.extra.get("placement")
    if not given:
        if os.path.exists(path):
            os.remove(path)
        return
    most = kernel_object.FROM_ZERO_ALIGNMENT
    with open(path, "w") as f:
        for a in ctx.spec.args:
            at = given[a.name]
            f.write(kernel_object.tensor_addr_line(a.name, at, a.nbytes, min(at & -at or most, most), a.role))


FP8_DTYPES = ("float8_e5m2", "float8_e4m3fn")


def _np_dtype(name):
    from .verify import NP_DTYPE
    return NP_DTYPE[name]


# --------------------------------------------------------------------------
# prepare-togsim -- the raw runtime-attribute records as TOGSim reads them
# --------------------------------------------------------------------------
def stage_prepare_togsim(ctx):
    """Convert the raw records the run left under runtime/runtime_attribute/ (one <worker>.rec each, found by
    listing the directory) into attr_<key>_<id>.bin and programs.bin, expanding a gather's index with this
    workdir's own kernel.json, and remove them, since TOGSim refuses other files there; a kernel with no
    runtime attributes has nothing to convert."""
    from pytorchsim_triton_compiler.runtime import togsim_input
    runtime = _run(ctx).runtime_dir
    manifest = kernel_object.read(ctx.workdir)
    if not manifest.get("runtime_attributes"):
        return runtime
    out = os.path.join(runtime, kernel_object.RUNTIME_ATTRIBUTE_DIR)
    workers = sorted(int(n[:-4]) for n in os.listdir(out) if n.endswith(".rec"))
    try:
        records = togsim_input.collect_records(manifest, runtime, workers)
        records = togsim_input.expand_gather_positions(records, manifest)
    except kernel_object.ObjectError as e:
        raise StageError("prepare-togsim", str(e)) from None
    keys, nbytes = togsim_input.write_togsim_files(records, out)
    for w in workers:
        os.remove(os.path.join(runtime, kernel_object.record_file(w)))
    ctx.log(f"[qemu] runtime attributes of {len(keys)} program(s), {nbytes} record bytes, in {out}")
    return runtime


# --------------------------------------------------------------------------
# verify -- compare against the torch reference
# --------------------------------------------------------------------------
def stage_verify(ctx):
    import torch
    from . import verify

    run = _run(ctx)
    runtime = run.runtime_dir
    if run.inputs is None:
        run.inputs = ctx.spec.make_inputs(torch, seed=0)
    if not run.raw_paths:
        for arg in ctx.spec.args:
            run.raw_paths[arg.name] = os.path.join(runtime, f"{arg.name}.raw")

    ok, lines = verify.compare(ctx.spec, run.raw_paths, run.inputs, torch)
    for line in lines:
        print(line)
        ctx.log(line)

    # A kernel the linalg lowering itself miscompiles cannot be made to match from
    # here, and leaving it as a bare FAIL means nobody can tell it from a
    # regression we caused. The numbers are still COMPUTED and printed -- what
    # the marker changes is only whether the mismatch is news.
    known = ctx.spec.extra.get("upstream_miscompile")
    if known:
        if ok:
            ctx.warn(f"marked upstream_miscompile but the numbers MATCH now -- "
                     f"re-check the marker: {known}")
        else:
            ctx.warn(f"numbers not trusted (known miscompile in the linalg lowering): "
                     f"{known}")
        return runtime

    if not ok:
        raise StageError("verify", "numerical mismatch against the torch reference")
    return runtime


# --------------------------------------------------------------------------
# the --tog branch -- check the TOG against what was compiled
# --------------------------------------------------------------------------
def stage_togcheck(ctx):
    """Record tog.so's callbacks and hold them against kernel.json and the post-vcix IR.

    THE COMPILER EMITS, THE SUITE RUNS: this dlopens what stage `tog` built,
    which the compiler will not do, for the same reason `qemu` lives here.
    """
    from . import tog_record

    if tog_record.waits_for_a_run(ctx.workdir):
        ctx.log("[togcheck] the TOG reads runtime attributes and no run has left them: not checked before one does")
        return ctx.workdir
    problems, notes = tog_record.check(ctx.workdir)
    for note in notes:
        ctx.warn(f"[togcheck] {note}")
    for problem in problems:
        ctx.log(f"[togcheck] {problem}")
    if problems:
        # ONE LINE, because the sweep reports one line per kernel and reads the
        # first indented line under the banner. The rest are in the log, which
        # the report already names.
        raise StageError("togcheck", problems[0] + (
            f"  (+{len(problems) - 1} more, see the log)"
            if len(problems) > 1 else ""))
    ctx.log(f"[togcheck] the TOG agrees with the manifest and the IR"
            + (f" ({len(notes)} approximation(s) noted)" if notes else ""))
    return ctx.workdir


def time_launch(req):
    """gem5's tile cycles and TOGSim's grid on the machine file (read before gem5 runs); total_cycles is the
    launch's, kernel_cycles the same."""
    machine = as_compiled.machine_file(req)
    togsim = device.get("togsim")
    cycles, windows = device.get("gem5").measure(req, ports=True)
    result = togsim.simulate(req, machine, cycles, windows)
    result.update(kernel_cycles=result["total_cycles"])
    return result


def stage_timing(ctx):
    """The gem5 device times one sample tile, the TOGSim device the whole grid on its TOG;
    togsim.json also names the model library gem5 ran the tile on."""
    import json
    req = device.Launch(
        obj_dir=ctx.workdir,
        manifest=kernel_object.read(ctx.workdir),
        runtime_dir=_run(ctx).runtime_dir,
        raw_paths={},
        log=ctx.log,
        run=lambda stage, cmd, **kw: run_tool(ctx, stage, cmd, **kw),
        step=timer.PROF.step,
        error=lambda message, **kw: StageError("timing", message, **kw))
    result = time_launch(req)
    result["model"] = as_compiled.run_options(req)["model"]
    path = os.path.join(ctx.workdir, "togsim.json")
    with open(path, "w") as fh:
        json.dump(result, fh, indent=2)
        fh.write("\n")
    print(f"TOGSIM CYCLES: {result['total_cycles']}  (rows {result['tile_cycles']})")
    for unit, u in result.get("units", {}).items():
        print(f"UNIT {unit}: utilization {u['utilization']:.4f}, active_cycles {u['active_cycles']}, "
              f"idle_cycles {u['idle_cycles']} (from TOGSim)")
    return path

