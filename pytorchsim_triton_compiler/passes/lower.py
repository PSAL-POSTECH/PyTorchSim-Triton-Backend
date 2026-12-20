"""Step target-specific: 2-target-independent.mlir -> TO_CUSTOM (vector widths, the target's lowering) ->
3-target-specific.mlir, the IR the TOG reads, -> TO_LLVM -> 4-codegen.mlir, nothing but LLVM, func and vcix. A pass with
MARKERS runs only when one is in the module; with ctx.dump_passes each pass's IR goes to passes/<layer>/NN-<name>."""
import os
import shutil
import tempfile
import time

from ..driver import machine
from .. import toolchain
from ..contract.target import TargetError
from ..driver import timer
from ..driver.stage import SpadOverflow, StageError, dumps_passes
from . import TargetPasses, dump_name, expand, forbidden, forbidden_ops, names, pass_name
from .utils import matmul
from .utils.math_ops import RVV_MATH, RVV_NO_INSTRUCTION, MathUnlowered
from .transforms import materialize_scratchpad_buffers
from .analysis import verify_scratchpad_containment, verify_lane_values_stay_vector
from .utils.ir_utils import module_facts, walk
from .utils.register_groups import LaneBroadcastRefused, LaneReductionRefused
from ..dialect.pytorchsim import ConvertLayoutOp, GatherOp, LaneIdOp
from .utils.bank_layout import DISTRIBUTED_REDUCTION_OP
from ..targets.compiler import PassGateError
from ..targets import target
from ..codegen import codegen

# Where the target's LOWER_PASSES run: every layout convert and every pytorchsim op its units compute is
# its own op after them.
TARGET_LOWER = TargetPasses("LOWER_PASSES", matmul.MATMUL_OPS + (
    LaneIdOp.OPERATION_NAME, DISTRIBUTED_REDUCTION_OP, GatherOp.OPERATION_NAME, ConvertLayoutOp.OPERATION_NAME))

# What the codegen's TO_LLVM output must hold, checked once it is done (the pipeline's invariant checks, not
# passes); the scratchpad's containment is no check here: materialize-scratchpad-buffers runs
# verify_scratchpad_containment first, as its precondition.
LLVM_CHECKS = [verify_lane_values_stay_vector]

LAYER_DIR = "passes/3-target-specific"
CUSTOM = "3-target-specific.mlir"
LOWERED = "4-codegen.mlir"


def _to_custom(ctx, src, custom, passes, dump, emit, subtarget, dims):
    """TO_CUSTOM over 2-target-independent.mlir into 3-target-specific.mlir, stamped with the widths it built at."""
    from . import widths
    ctx.dot_widths.clear()
    try:
        run_module_passes(src, custom, passes, dump=dump, emit=emit,
                          forbids_extra=ctx.spec.extra,
                          subtarget=subtarget, vectorlane=subtarget.vector_lanes, descriptor_dims=dims,
                          grid=ctx.grid_bound,
                          lmul=ctx.lmul, loop_lmul=dict(ctx.loop_lmul), dot_lmul=dict(ctx.dot_lmul),
                          dot_widths=ctx.dot_widths, vlen=machine.VLEN_BITS,
                          arg_numels={i: a.numel for i, a in enumerate(ctx.spec.args)})
    except SpadOverflow as e:
        e.artifact = e.artifact or src
        raise
    except Exception as e:  # noqa: BLE001
        raise StageError("target-specific", str(e), artifact=src, stderr=repr(e)) from e
    widths.stamp_file(custom, **widths.decision(ctx.lmul, ctx.loop_lmul, ctx.dot_lmul))


def custom_passes(subtarget=None):
    """The target-specific layer's passes as `subtarget`'s target states them (Target.TO_CUSTOM)."""
    return list(target(subtarget).TO_CUSTOM)


def recipe():
    """The stage's passes; without a machine, TO_CUSTOM alone, as TO_LLVM is the machine's codegen's."""
    try:
        t = machine.subtarget()
    except TargetError:
        t = None
    custom = " -> ".join(names(custom_passes())) + f" -> {CUSTOM}" + (f"   (subtarget {t.name})" if t else "")
    if t is None:
        return [custom, f"<the codegen's TO_LLVM> -> {LOWERED}   (no machine named)"]
    return [custom, " -> ".join(map(pass_name, codegen(t).TO_LLVM)) + f" -> {LOWERED}"]


def run(ctx):
    """TO_CUSTOM then TO_LLVM, whose passes are dumped once the widths are settled. A run from an input and
    widths an earlier target-specific run had writes the 3-target-specific.mlir, dumps and matmul streams TO_CUSTOM made
    then (ctx.custom_kept, one per input and widths: the kernel's, each loop's and each stream's) instead of running it again."""
    src = ctx.path("2-target-independent.mlir")
    custom = ctx.path(CUSTOM)
    out = ctx.path(LOWERED)
    toolchain.ensure_bindings()

    pass_dir = pass_dir_for(ctx, LAYER_DIR)
    mark = [time.perf_counter()]

    def dump(name, module):
        timer.PROF.add_pass(name, time.perf_counter() - mark[0])
        mark[0] = time.perf_counter()

    def emit_custom(stem, module):
        if dumps_passes(ctx):
            with open(os.path.join(pass_dir, f"{stem}.mlir"), "w") as f:
                f.write(str(module))

    def emit_llvm(stem, module):
        if dumps_passes(ctx):
            with open(os.path.join(llvm_dir, f"{stem}.mlir"), "w") as f:
                f.write(str(module))

    def lap(name):
        timer.PROF.add_pass(name, time.perf_counter() - mark[0])
        mark[0] = time.perf_counter()

    subtarget = machine.subtarget()
    llvm_dir = pass_dir_for(ctx, f"passes/4-codegen-{codegen(subtarget).NAME}")
    try:
        passes = custom_passes(subtarget)
        dims = target(subtarget).DMA_DIMS
    except PassGateError as e:
        raise StageError("target-specific", str(e), artifact=src) from e
    ctx.log(f"[target-specific] TO_CUSTOM for {subtarget.name} ({', '.join(subtarget.isa)}): "
            + " -> ".join(names(passes)))
    with open(src) as f:
        key = (f.read(), ctx.lmul, tuple(sorted(ctx.loop_lmul.items())), tuple(sorted(ctx.dot_lmul.items())))
    if not hasattr(ctx, "custom_kept"):
        ctx.custom_kept = {}
    kept = ctx.custom_kept.get(key)
    if kept is not None:
        text, dumped, streams = kept
        for name, body in dumped:
            with open(os.path.join(pass_dir, name), "w") as f:
                f.write(body)
        with open(custom, "w") as f:
            f.write(text)
        ctx.dot_widths.clear()
        ctx.dot_widths.update(streams)
        mark[0] = time.perf_counter()
    else:
        _to_custom(ctx, src, custom, passes, dump, emit_custom, subtarget, dims)
        dumped = ([(n, open(os.path.join(pass_dir, n)).read()) for n in sorted(os.listdir(pass_dir))]
                  if dumps_passes(ctx) else [])
        ctx.custom_kept[key] = (open(custom).read(), dumped, dict(ctx.dot_widths))
    ctx.log(f"[target-specific] TO_CUSTOM done ({', '.join(names(passes))})")
    if ctx.dot_widths:
        ctx.log("[target-specific] matmul streams: " + ", ".join(f"LMUL {w} in dot {n}"
                                                      for n, w in sorted(ctx.dot_widths.items())))
    for why in kept_apart(custom):
        ctx.log(f"[target-specific] {matmul.KEPT_APART}: {why}")

    cg = codegen(subtarget)
    settled = ctx.loops_settled or not cg.RETRIES
    try:
        reserved = to_llvm(custom, out, dump=dump if settled else lambda name, _: lap(name),
                           emit=emit_llvm if settled else None, subtarget=subtarget, log=ctx.log, promote=settled,
                           lap=lap)
    except (LaneBroadcastRefused, LaneReductionRefused,
            verify_scratchpad_containment.ScratchpadOverrun,
            materialize_scratchpad_buffers.ScratchpadAllocRefused,
            verify_lane_values_stay_vector.LaneValueMadeScalar,
            verify_lane_values_stay_vector.ScratchpadAccessRefused,
            *cg.REFUSALS) as e:
        raise StageError("target-specific", str(e), artifact=custom) from e
    ctx.log(f"[target-specific] scratchpad reserved for {len(reserved)} global(s): "
            + " ".join(f"{n}={c}x{e}" for n, c, e in reserved))
    if dumps_passes(ctx):
        ctx.log(f"[target-specific] per-pass IR in {pass_dir}/ and {llvm_dir}/")
    ctx.log("[target-specific] standard lowering to LLVM dialect done")

    if cg.RETRIES:
        _lower_without_records(ctx, custom, out, subtarget)

    residue = sorted({name.split(".")[0] for name in ops_in_file(out)} - set(cg.DIALECTS))
    if residue:
        raise StageError("target-specific", f"non-LLVM dialects survive lowering: {residue}", artifact=out)
    return out


def unlowered_math(names):
    """Which of the op names `names` the base ISA has no instruction for: a math op outside RVV_MATH, and
    RVV_NO_INSTRUCTION's."""
    return sorted(n for n in names if n.startswith("math.") and n not in RVV_MATH or n in RVV_NO_INSTRUCTION)


def run_module_passes(in_path, out_path, passes, dump=None, emit=None, **opts):
    """Parse `in_path` once and run, in order, each pass with no MARKERS or one of whose MARKERS is an op of the module;
    print once to `out_path`, or copy `in_path` when no pass ran. Where the passes end, what they left of FORBIDS
    and every math op the base ISA cannot run is refused; `emit(stem, module)` takes each pass's IR."""
    from mlir.ir import Context, Module, Location
    ctx = Context()
    ctx.allow_unregistered_dialects = True
    ran = False
    with ctx, Location.unknown():
        with open(in_path) as f:
            module = Module.parse(f.read())
        held = ops_held(module)
        at = 0
        for p in expand(passes):
            if isinstance(p, TargetPasses):
                left = forbidden_ops(p.FORBIDS, module)
                if left:
                    shown = ", ".join(f"{n} x{c}" for n, c, _ in left)
                    raise RuntimeError(f"{p} ({', '.join(names([p]))}) left {shown}, which every pass after "
                                       f"them assumes gone. First one: {left[0][2]}")
                math = (unlowered_math(ops_held(module))
                        if target(opts["subtarget"]).CODEGEN == "riscv" else [])
                if math:
                    st = opts["subtarget"]
                    raise MathUnlowered(
                        f"{', '.join(math)} reached the end of {p} ({type(target(st)).__name__}) on "
                        f"{st.name} (isa {', '.join(st.isa)}): the base ISA has no instruction for it, the "
                        f"target's LOWER_PASSES do not lower it, and no expansion of it exists here")
                continue
            at += 1
            if hasattr(p, "MARKERS") and held.isdisjoint(p.MARKERS):
                continue
            p.run(module, **opts)
            ran = True
            nm = pass_name(p)
            ops = list(walk(module.operation))
            left = forbidden(nm, module, opts.get("forbids_extra"), ops)
            if left:
                shown = ", ".join(f"{n} x{c}" for n, c, _ in left)
                raise RuntimeError(
                    f"{nm} declared these would not survive it and they did: "
                    f"{shown}. First one: {left[0][2]}")
            if dump is not None:
                dump(nm, module)
            if emit is not None:
                emit(f"{at:02d}-{dump_name(p)}", module)
            held = {op.name for op in ops}
        out = module.operation.get_asm(enable_debug_info=True) if ran else None

    if out is None:
        if out_path != in_path:
            shutil.copyfile(in_path, out_path)
        return False
    write_atomic(out_path, out)
    return True


def to_llvm(in_path, out_path, timing=False, dump=None, emit=None, *, subtarget, log=None, records_kept=True,
            promote=True, checked=True, lap=None):
    """TO_LLVM as `subtarget` runs it over `in_path`, written to `out_path`; return the scratchpad
    reservations. timing=True erases the DMA, for the one-tile binary gem5 times; records_kept=False
    the runtime attribute records alone; `log(line)` takes what a pass reports; promote=False keeps
    one-trip loops loops while the retry sets widths; checked=False skips the checks, for a cut of a kernel
    whose own target-specific step ran them; `lap(name)` times a step that writes no dump; `emit(stem, module)`
    takes each pass's IR under the stem NN-<name>, NN its place in TO_LLVM."""
    from mlir.ir import Context, Module, Location
    ctx = Context()
    ctx.allow_unregistered_dialects = True
    with ctx, Location.unknown():
        with open(in_path) as f:
            module = Module.parse(f.read())
        reserved = None
        passes = codegen(subtarget).TO_LLVM
        for at, p in enumerate(passes, 1):
            got = p.run(module, timing=timing, vectorlane=subtarget.vector_lanes, subtarget=subtarget,
                        dump=dump, log=log, records_kept=records_kept, promote=promote, checked=checked,
                        lap=lap)
            if p is passes[-1]:
                reserved = got
            elif dump is not None:
                dump(pass_name(p), module)
            if emit is not None:
                emit(f"{at:02d}-{dump_name(p)}", module)
        for check in LLVM_CHECKS if checked else ():
            check.run(module, subtarget=subtarget)
            if lap is not None:
                lap(pass_name(check))
        # every function a debug scope, so the loop locations legalize gave survive into the LLVM
        # IR as locations llc's regalloc remarks report (elf/build.py, read_places)
        from mlir.passmanager import PassManager
        PassManager.parse("builtin.module(ensure-debug-info-scope-on-llvm-func)").run(
            module.operation)
        with open(out_path, "w") as f:
            f.write(module.operation.get_asm(enable_debug_info=True))
        module_facts(out_path, module)
    return reserved


NO_RECORDS = "codegen/no-records/4-codegen.mlir"
"""3-target-specific.mlir lowered with its runtime attribute records erased, when it has any: what the binary
step decides the transform's widths on, since the timed binary has no records either."""


def _lower_without_records(ctx, custom, out, subtarget):
    from .transforms.lower_runtime_attributes import TABLE
    path = ctx.path(NO_RECORDS)
    if os.path.exists(path):
        os.remove(path)
    if not module_states(out, TABLE):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with timer.PROF.step("no-records-lower"):
        to_llvm(custom, path, subtarget=subtarget, records_kept=False, promote=ctx.loops_settled,
                checked=False)
    ctx.log(f"[target-specific] {NO_RECORDS}: the records erased, for the spill check the widths answer to")


def module_states(path, name):
    """Whether the module at `path` carries the attribute `name`."""
    from .utils.ir_utils import module_facts
    return name in module_facts(path)[0]


def ops_in_file(path):
    """The name of every op in the module at `path`, read from a parse of it."""
    from mlir.ir import Context, Module
    ctx = Context()
    ctx.allow_unregistered_dialects = True
    with ctx, open(path) as f:
        return ops_held(Module.parse(f.read()))


def kept_apart(path):
    """What each op of the module at `path` stamped with matmul.KEPT_APART says: why a loop
    beside a dot was left a loop."""
    from mlir.ir import Context, Module, StringAttr
    ctx = Context()
    ctx.allow_unregistered_dialects = True
    with ctx, open(path) as f:
        module = Module.parse(f.read())
        return [StringAttr(o.attributes[matmul.KEPT_APART]).value
                for o in walk(module.operation) if matmul.KEPT_APART in o.attributes]


def ops_held(module):
    """The name of every op under `module` -- what a pass's MARKERS, op names all, are read
    against: a pass has work in a module that holds one of them."""
    return {op.name for op in walk(module.operation)}


def pass_dir_for(ctx, name):
    """The workdir's `name` dump directory, emptied when this run writes it (ctx.dump_passes) and gone
    when it does not: either way no dump of an earlier run is left to read as this one's."""
    path = ctx.path(name)
    if dumps_passes(ctx):
        return fresh_dir(path)
    shutil.rmtree(path, ignore_errors=True)
    return path


def fresh_dir(path):
    """`path` as an empty directory: a pass dump left from an earlier run would read as this one's."""
    os.makedirs(path, exist_ok=True)
    for stale in os.listdir(path):
        os.remove(os.path.join(path, stale))
    return path


def write_atomic(out_path, text):
    """`text` into `out_path` through a temporary file beside it, so no reader sees it half written."""
    d = os.path.dirname(os.path.abspath(out_path)) or "."
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, out_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
