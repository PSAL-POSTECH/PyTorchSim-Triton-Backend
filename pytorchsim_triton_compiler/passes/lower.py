"""Step target-specific: 2-target-independent.mlir -> TO_CUSTOM (vector widths, the target's lowering) ->
3-target-specific.mlir, the IR the TOG reads. A pass with MARKERS runs only when one is in the module; with
ctx.dump_passes each pass's IR goes to passes/<layer>/NN-<name>. to_llvm runs the codegen's TO_LLVM, for the codegen step."""
import os
import shutil
import tempfile
import time

from ..contract import machine
from .. import toolchain
from ..contract.target import TargetError
from ..driver import timer
from ..contract.stage_error import SpadOverflow, StageError
from ..driver.stage import dumps_passes
from . import TargetPasses, dump_name, expand, forbidden, forbidden_ops, names, pass_name
from .utils import matmul
from .utils.math_ops import RVV_MATH, RVV_NO_INSTRUCTION, STANDARD, MathUnlowered
from .utils.ir_utils import module_facts, walk
from ..dialect.pytorchsim import ConvertLayoutOp, GatherOp, LaneIdOp
from .utils.bank_layout import DISTRIBUTED_REDUCTION_OP
from ..targets.compiler import PassGateError
from ..targets import target
from ..codegen import codegen

# Where the target's LOWER_PASSES run: every layout convert, every math function and every pytorchsim op its
# units compute is its own op after them.
TARGET_LOWER = TargetPasses("LOWER_PASSES", matmul.MATMUL_OPS + (
    LaneIdOp.OPERATION_NAME, DISTRIBUTED_REDUCTION_OP, GatherOp.OPERATION_NAME, ConvertLayoutOp.OPERATION_NAME)
    + tuple(STANDARD))

LAYER_DIR = "passes/3-target-specific"
CUSTOM = "3-target-specific.mlir"
LOWERED = "4-codegen.mlir"


def _to_custom(ctx, src, custom, passes, dump, emit, subtarget, dims):
    """TO_CUSTOM over 2-target-independent.mlir into 3-target-specific.mlir; what its dots say of the loops
    they left (kept_apart)."""
    try:
        return run_module_passes(src, custom, passes, dump=dump, emit=emit,
                          forbids_extra=ctx.spec.extra,
                          subtarget=subtarget, vectorlane=subtarget.vector_lanes, descriptor_dims=dims,
                          grid=ctx.grid_bound,
                          lmul=machine.ISA_MAX_LMUL, vlen=machine.VLEN_BITS)
    except SpadOverflow as e:
        e.artifact = e.artifact or src
        raise
    except Exception as e:  # noqa: BLE001
        raise StageError("target-specific", str(e), artifact=src, stderr=repr(e)) from e


def custom_passes(subtarget=None):
    """The target-specific layer's passes as `subtarget`'s target states them (Target.TO_CUSTOM)."""
    return list(target(subtarget).TO_CUSTOM)


def recipe():
    """The stage's passes: TO_CUSTOM, as the machine's target states them."""
    try:
        t = machine.subtarget()
    except TargetError:
        t = None
    return [" -> ".join(names(custom_passes())) + f" -> {CUSTOM}" + (f"   (subtarget {t.name})" if t else "")]


def run(ctx):
    """TO_CUSTOM over 2-target-independent.mlir into 3-target-specific.mlir."""
    src = ctx.path("2-target-independent.mlir")
    custom = ctx.path(CUSTOM)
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

    subtarget = machine.subtarget()
    try:
        passes = custom_passes(subtarget)
        dims = target(subtarget).DMA_DIMS
    except PassGateError as e:
        raise StageError("target-specific", str(e), artifact=src) from e
    ctx.log(f"[target-specific] TO_CUSTOM for {subtarget.name} ({', '.join(subtarget.isa)}): "
            + " -> ".join(names(passes)))
    kept = _to_custom(ctx, src, custom, passes, dump, emit_custom, subtarget, dims)
    ctx.log(f"[target-specific] TO_CUSTOM done ({', '.join(names(passes))})")
    for why in kept:
        ctx.log(f"[target-specific] {matmul.KEPT_APART}: {why}")
    if dumps_passes(ctx):
        ctx.log(f"[target-specific] per-pass IR in {pass_dir}/")
    return custom


def unlowered_math(names):
    """Which of the op names `names` the base ISA has no instruction for: a math op outside RVV_MATH, and
    RVV_NO_INSTRUCTION's."""
    return sorted(n for n in names if n.startswith("math.") and n not in RVV_MATH or n in RVV_NO_INSTRUCTION)


def run_module_passes(in_path, out_path, passes, dump=None, emit=None, forbids_extra=None, **opts):
    """Parse `in_path` once and run, in order, each pass with no MARKERS or one of whose MARKERS is an op of the module;
    print once to `out_path`, or copy `in_path` when no pass ran; return what the module's ops say of the
    loops left beside a dot (kept_apart). Where the passes end, what they left of FORBIDS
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
            left = forbidden(dump_name(p) if ".targets." in p.__name__ else nm, module,
                              forbids_extra, ops)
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
        kept = kept_apart(module)

    if out is None:
        if out_path != in_path:
            shutil.copyfile(in_path, out_path)
        return kept
    write_atomic(out_path, out)
    return kept


def to_llvm(in_path, out_path, timing=False, dump=None, emit=None, *, subtarget, log=None, checked=True, lap=None):
    """TO_LLVM as `subtarget` runs it over `in_path`, written to `out_path`; return the scratchpad
    reservations. timing=True erases the DMA and the runtime attribute records, for the one-tile binary gem5 times;
    `log(line)` takes what a pass reports; checked=False skips the checks, for a cut of a kernel
    whose own codegen step ran them; `lap(name)` times a step that writes no dump; `emit(stem, module)`
    takes each pass's IR under the stem NN-<name>, NN its place in TO_LLVM."""
    from mlir.ir import Context, Module, Location
    ctx = Context()
    ctx.allow_unregistered_dialects = True
    with ctx, Location.unknown():
        with open(in_path) as f:
            module = Module.parse(f.read())
        reserved = lower_to_llvm(module, timing, dump, emit, subtarget=subtarget, log=log, checked=checked, lap=lap)
        write_lowered(out_path, module)
    return reserved


def lower_to_llvm(module, timing=False, dump=None, emit=None, *, subtarget, log=None, checked=True, lap=None):
    """to_llvm over `module` in place, in the context it was made in; return the scratchpad reservations."""
    reserved = None
    passes = codegen(subtarget).TO_LLVM
    for at, p in enumerate(passes, 1):
        got = p.run(module, timing=timing, vectorlane=subtarget.vector_lanes, subtarget=subtarget,
                    dump=dump, log=log, checked=checked, lap=lap)
        if p is passes[-1]:
            reserved = got
        elif dump is not None:
            dump(pass_name(p), module)
        if emit is not None:
            emit(f"{at:02d}-{dump_name(p)}", module)
    for check in codegen(subtarget).CHECKS if checked else ():
        check.run(module, subtarget=subtarget)
        if lap is not None:
            lap(pass_name(check))
    return reserved


def write_lowered(path, module):
    """`module`, the LLVM-dialect module, written to `path` for the tools that read a file."""
    with open(path, "w") as f:
        f.write(module.operation.get_asm(enable_debug_info=True))
    module_facts(path, module)


def ops_in_file(path):
    """The name of every op in the module at `path`, read from a parse of it: for a caller with only the file."""
    from mlir.ir import Context, Module
    ctx = Context()
    ctx.allow_unregistered_dialects = True
    with ctx, open(path) as f:
        return ops_held(Module.parse(f.read()))


def kept_apart(module):
    """What each op of `module` stamped with matmul.KEPT_APART says: why a loop
    beside a dot was left a loop."""
    from mlir.ir import StringAttr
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
