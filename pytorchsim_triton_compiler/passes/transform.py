"""Step target-independent: 1-frontend.mlir -> 2-target-independent.mlir, PHASES in order. Every pass's IR goes
to passes/2-target-independent/ as NN-<name>, NN its place in PHASES, and is held to three checks: no memref stride of zero, nothing left the pass
FORBIDS, and -- on the input -- no element type the machine does not run."""
import os
import time

from ..driver import machine
from .. import toolchain
from ..contract.stop import Reason, Refusal
from ..contract.target import FP8_EXTENSION, TargetError
from ..driver import stats, timer
from ..driver.stage import StageError, dumps_passes
from .transforms import (
    expand_unsupported_ops, materialize_layouts, fuse_elementwise_ops, drop_unread_padding, bufferize,
    vectorize, resolve_masks, round_dot_operands, mark_runtime_attributes)
from .conversion import tts_to_pytorchsim
from . import dump_name, forbidden, forbids, names, pass_name
from .utils.ir_utils import LANES_ATTR, elem_type, funcs, lanes_of_module, values, walk
from .utils.linear_layout import get_bases
from .lower import pass_dir_for
from ..targets.compiler import PassGateError

PHASES = [
    ("tts -> transfers", [round_dot_operands, resolve_masks, expand_unsupported_ops, tts_to_pytorchsim]),
    ("layout made into shapes", [materialize_layouts]),
    ("fusion after layout", [fuse_elementwise_ops]),
    ("tiles fit to their numel", [drop_unread_padding]),
    ("tensor -> memref", [bufferize]),
    ("the machine is known", [vectorize, mark_runtime_attributes]),
]

MACHINE_KNOWN = "the machine is known"

SUPPORTED_DTYPES = frozenset((
    "i1", "i8", "i16", "i32", "i64",
    "f16", "f32", "f64", "bf16",
))
# The 8-bit floats, run on a machine whose isa names FP8_EXTENSION (fp8_to_zvfp8 lowers them) or whose target's own
# units convert them (Target.converts_fp8).
FP8_DTYPES = frozenset(("f8E5M2", "f8E4M3FN"))


def recipe():
    try:
        t = machine.subtarget()
    except TargetError:
        t = None
    return [f"{title}: " + " -> ".join(names(ps)) for title, ps in PHASES] + [
        "-> 2-target-independent.mlir" + (f"   (subtarget {t.name})" if t else "")]


def _set_grid_bound(ctx, module):
    """ctx.grid_bound: the size per axis the compile assumes of a launch (liveness.grid_bound), read once
    from the IR the passes start from and kept for the target-specific step and kernel.json."""
    from .utils.liveness import grid_bound
    ctx.grid_bound = grid_bound(module, ctx.spec.grid, ctx.spec.grid_rule)


def run(ctx):
    """2-target-independent.mlir keeps its locations. No pass here reads a vector width: the spill retry
    narrows them in the target-specific step, so this runs once."""
    src, out = ctx.path("1-frontend.mlir"), ctx.path("2-target-independent.mlir")
    toolchain.ensure_bindings()
    from mlir.ir import Context, Module, Location

    with open(src) as f:
        text = f.read()
    ran_phases = PHASES

    opts = dict(arg_numels={i: a.numel for i, a in enumerate(ctx.spec.args)},
                grid=tuple(ctx.spec.grid))
    known = dict(opts, lanes=machine.VECTORLANE_SIZE)
    first_known = [title for title, _ in ran_phases].index(MACHINE_KNOWN)
    mlir_ctx = Context()
    mlir_ctx.allow_unregistered_dialects = True
    pass_dir = pass_dir_for(ctx, "passes/2-target-independent")
    mark = [time.perf_counter()]

    def dump(name, module, stem=None):
        timer.PROF.add_pass(name, time.perf_counter() - mark[0])
        path = os.path.join(pass_dir, f"{stem or name}.mlir")
        if dumps_passes(ctx) and stem:
            with open(path, "w") as f:
                f.write(str(module))
        try:
            _verify_no_zero_stride(name, module, path)
            _check_forbids(ctx, name, module, path)
        except StageError:
            if not (dumps_passes(ctx) and stem):  # the refusal names this file: write the one it names
                os.makedirs(pass_dir, exist_ok=True)
                with open(path, "w") as f:
                    f.write(str(module))
            raise
        mark[0] = time.perf_counter()

    passes = [(p, i >= first_known) for i, (_, ps) in enumerate(ran_phases) for p in ps]
    stems = {p: f"{n:02d}-{dump_name(p)}" for n, (p, _) in enumerate(passes, 1)}
    with mlir_ctx, Location.unknown():
        module = Module.parse(text)
        _set_grid_bound(ctx, module)
        known["grid"] = opts["grid"] = ctx.grid_bound
        dump("input", module)
        _refuse_other_lane_count(module, src)
        _refuse_unsupported_dtypes(module)
        for p, at in passes:
            try:
                p.run(module, **(known if at else opts))
            except PassGateError as e:
                raise StageError("target-independent", str(e), artifact=src) from e
            dump(pass_name(p), module, stems[p])
        counts = stats.count(module)
        uniform = stats.count_uniform(module)
        result = module.operation.get_asm(enable_debug_info=True)
    with open(out, "w") as f:
        f.write(result)

    if dumps_passes(ctx):
        ctx.log(f"[target-independent] per-pass IR in {pass_dir}/")
    for title, ps in ran_phases:
        ctx.log(f"[target-independent] {title}: " + " -> ".join(names(ps)))
    stats.write(ctx.workdir, counts, uniform)
    moves = counts["moves"]
    ctx.log(f"[target-independent] DMA: {counts['loads']} loads, {counts['stores']} stores; "
            f"moves on the target's units and lane reduces: {sum(moves.values())}"
            + (" (" + ", ".join(f"{k} {n}" for k, n in sorted(moves.items()))
               + ")" if moves else ""))
    return out


def _refuse_other_lane_count(module, src):
    """The one place the IR's lane count meets the machine's: the module's LANES_ATTR, and the lane
    bases of every #ttg.linear in it, must say the machine's lanes, since below here passes read the
    lane count from either (an 07 kept from another subtarget, or edited out of step, stops here)."""
    from mlir.ir import RankedTensorType
    try:
        said = lanes_of_module(module)
    except ValueError as e:
        raise StageError("target-independent", str(e), artifact=src) from None
    if said != machine.VECTORLANE_SIZE:
        raise StageError("target-independent", f"the module was made for {said} lanes ({LANES_ATTR}) and "
                         f"the machine has {machine.VECTORLANE_SIZE}", artifact=src)
    for v in values(module.operation):
        if not isinstance(v.type, RankedTensorType) or v.type.encoding is None:
            continue
        bases = get_bases(v.type.encoding)
        if bases is not None and 1 << len(bases[1]) != said:
            raise StageError("target-independent", f"a tile of {1 << len(bases[1])} lanes in a module made for "
                             f"{said} ({LANES_ATTR}): {v.type}", artifact=src)


class DtypeNotRun(NotImplementedError, Refusal):
    """An element type this machine does not run."""
    reason = Reason.DTYPE_NOT_RUN


def _refuse_unsupported_dtypes(module):
    from mlir.ir import FloatType, IntegerType, Type
    from ..targets import target
    try:
        sub = machine.subtarget()
        fp8 = FP8_EXTENSION in sub.isa or target(sub).converts_fp8(sub)
    except (TargetError, PassGateError):
        fp8 = False
    names = SUPPORTED_DTYPES | (FP8_DTYPES if fp8 else frozenset())
    allowed = {Type.parse(name, context=module.context) for name in names}
    for func in funcs(module):
        for op in walk(func.operation):
            for v in list(op.operands) + list(op.results):
                t = elem_type(v)
                for cls in (IntegerType, FloatType):
                    try:
                        cls(t)
                    except (TypeError, ValueError):
                        continue
                    if t not in allowed:
                        why = (f"8-bit float runs only on a machine whose isa names {FP8_EXTENSION} or whose "
                               f"target converts it on its own units, and this one does neither"
                               if cls is FloatType and FloatType(t).width == 8 else
                               "SUPPORTED_DTYPES lists what was measured, and nothing lowers "
                               "the rest")
                        raise DtypeNotRun(
                            f"{t} is not an element type this machine runs -- {why}: {op}")


def _verify_no_zero_stride(name, module, artifact):
    from mlir.ir import MemRefType, StridedLayoutAttr
    for v in values(module.operation):
        ty = v.type
        if not (isinstance(ty, MemRefType) and isinstance(ty.layout, StridedLayoutAttr)):
            continue
        strides = list(ty.layout.strides)
        if 0 in strides:
            raise StageError(
                "target-independent",
                f"{name} left a memref type with a zero stride: "
                f"{ty}. Our own MLIR parses that back and the "
                f"one reading the file may not -- PyTorchSim's says 'strides "
                f"must not be zero' -- so the refusal lands a stage later in "
                f"another repository. A unit axis does not move, which is what "
                f"the zero means; write 1, which names the same address. The IR "
                f"it produced is {artifact}.",
                artifact=artifact)


def _check_forbids(ctx, name, module, artifact):
    left = forbidden(name, module, ctx.spec.extra)
    if not left:
        return
    patterns, _, source = forbids(name)
    shown = ", ".join(f"{n} x{c}" for n, c, _ in left)
    total = sum(c for _, c, _ in left)
    said = [p for p in patterns if not p.startswith("-")]
    spared = len(patterns) - len(said)
    raise StageError(
        "target-independent",
        f"{name} left {total} op(s) it declared would not survive it: {shown}. "
        f"First at {left[0][2]}. {os.path.basename(source or '?')} declares "
        f"FORBIDS = {tuple(said)!r}"
        + (f" (and {spared} exemption(s))" if spared else "")
        + f", and every pass below {name} is written as though these do not "
        f"exist -- so whatever fails next would name something else. The IR it "
        f"produced is {artifact}.",
        artifact=artifact)
