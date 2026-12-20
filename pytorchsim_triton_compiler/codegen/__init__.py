"""Step codegen: 3-target-specific.mlir -> TO_LLVM -> 4-codegen.mlir -> codegen/<kernel>.elf (or the host's
executable) and kernel.json. What depends on the ISA, the memory model and the runtime is one directory each, as
targets/ does for the accelerator (codegen/<name>/, its Codegen subclass in compiler.py); a run's codegen is its
target's (Target.CODEGEN). This package names none."""
import importlib
import inspect
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODEGENS = {}


def names():
    """Every codegen: each directory here that is a package."""
    return tuple(sorted(n for n in os.listdir(_HERE) if os.path.isfile(os.path.join(_HERE, n, "__init__.py"))))


def _concrete(module, base):
    """The one concrete subclass of `base` `module` defines."""
    from ..targets.compiler import PassGateError
    found = [c for c in vars(module).values()
             if inspect.isclass(c) and issubclass(c, base) and not inspect.isabstract(c)]
    if len(found) != 1:
        raise PassGateError(f"{module.__name__} defines {len(found)} concrete {base.__name__} subclasses, "
                            f"not one: {found}")
    return found[0]


def codegen(subtarget=None):
    """The codegen of `subtarget`'s target (the machine's, unsaid): its compiler.py's Codegen subclass, made once."""
    from ..targets import target
    name = target(subtarget).CODEGEN
    if name not in names():
        from ..targets.compiler import PassGateError
        raise PassGateError(f"target {name!r}'s codegen is none the compiler builds: codegens {', '.join(names())}")
    if name not in _CODEGENS:
        from .base import Codegen
        _CODEGENS[name] = _concrete(importlib.import_module(f"{__name__}.{name}.compiler"), Codegen)()
    return _CODEGENS[name]


def recipe():
    """The build's recipe; without a machine, the line says so, as the recipe is the codegen of the machine's target."""
    from ..contract.target import TargetError
    try:
        from ..passes import lower as lowering, pass_name
        cg = codegen()
        return [" -> ".join(map(pass_name, cg.TO_LLVM)) + f" -> {lowering.LOWERED}", *cg.RECIPE]
    except TargetError:
        return ["<the codegen's build>   (no machine named)"]


def lower(ctx):
    """3-target-specific.mlir through the codegen's TO_LLVM into 4-codegen.mlir, nothing but its DIALECTS; with
    ctx.dump_passes each pass's IR goes to passes/4-codegen-<name>/NN-<pass>."""
    import os
    import time

    from mlir.ir import Context, Location, Module

    from .. import toolchain
    from ..contract import machine
    from ..driver import timer
    from ..contract.stage_error import StageError
    from ..driver.stage import dumps_passes
    from ..passes import lower as lowering
    from ..passes.analysis import verify_lane_values_stay_vector, verify_scratchpad_containment
    from ..passes.transforms import materialize_scratchpad_buffers

    src, out = ctx.path(lowering.CUSTOM), ctx.path(lowering.LOWERED)
    toolchain.ensure_bindings()
    subtarget = machine.subtarget()
    cg = codegen(subtarget)
    llvm_dir = lowering.pass_dir_for(ctx, f"passes/4-codegen-{cg.NAME}")
    mark = [time.perf_counter()]

    def lap(name):
        timer.PROF.add_pass(name, time.perf_counter() - mark[0])
        mark[0] = time.perf_counter()

    def emit(stem, module):
        if dumps_passes(ctx):
            with open(os.path.join(llvm_dir, f"{stem}.mlir"), "w") as f:
                f.write(str(module))

    try:
        mlir_ctx = Context()
        mlir_ctx.allow_unregistered_dialects = True
        with mlir_ctx, Location.unknown():
            with open(src) as f:
                module = Module.parse(f.read())
            reserved = lowering.lower_to_llvm(module, dump=lambda name, _: lap(name), emit=emit, subtarget=subtarget,
                                              log=ctx.log, lap=lap)
            residue = sorted({name.split(".")[0] for name in lowering.ops_held(module)} - set(cg.DIALECTS))
            lowering.write_lowered(out, module)
    except (verify_scratchpad_containment.ScratchpadOverrun,
            materialize_scratchpad_buffers.ScratchpadAllocRefused,
            verify_lane_values_stay_vector.LaneValueMadeScalar,
            verify_lane_values_stay_vector.ScratchpadAccessRefused,
            *cg.REFUSALS) as e:
        raise StageError("codegen", str(e), artifact=src) from e
    ctx.log(f"[codegen] scratchpad reserved for {len(reserved)} global(s): "
            + " ".join(f"{n}={c}x{e}" for n, c, e in reserved))
    if dumps_passes(ctx):
        ctx.log(f"[codegen] per-pass IR in {llvm_dir}/")
    ctx.log("[codegen] standard lowering to LLVM dialect done")
    if residue:
        raise StageError("codegen", f"non-LLVM dialects survive lowering: {residue}", artifact=out)


def run(ctx):
    lower(ctx)
    return codegen().build(ctx)
