"""Step target-specific: 2-target-independent.mlir -> the target's PASSES (vector widths, its lowering, the checks
of what it left) -> 3-target-specific.mlir, the IR the TOG reads; with ctx.dump_passes each pass's IR goes to
passes/3-target-specific/NN-<name>. Every target the compiler lowers for is one directory here, laid out as Triton's
third_party/<backend>/: its Python (SUBTARGETS in __init__.py, its Stage subclass in compiler.py); its dialect's C++
and CMakeLists.txt stay in targets/<target>/, where the dialect build finds them. This package names no target; it
finds them."""
import importlib
import os

from ...contract import machine
from ...contract.target import PassGateError, is_accel
from ..stage import concrete_stage

LAYER_DIR = "passes/3-target-specific"
CUSTOM = "3-target-specific.mlir"
LOWERED = "4-codegen.mlir"

_HERE = os.path.dirname(os.path.abspath(__file__))
_TARGETS = {}


def names():
    """Every target: each directory here that is a package and holds its Stage (compiler.py)."""
    return tuple(sorted(n for n in os.listdir(_HERE)
                        if os.path.isfile(os.path.join(_HERE, n, "__init__.py"))
                        and os.path.isfile(os.path.join(_HERE, n, "compiler.py"))))


def subtargets():
    """{accelerator: target}: the accelerators each target's __init__.py states in SUBTARGETS."""
    return {accel: name for name in names()
            for accel in importlib.import_module(f"{__name__}.{name}").SUBTARGETS}


def target_name(subtarget):
    """The target that lowers for `subtarget` (Subtarget.target: the machine file's `target`, else the one
    whose SUBTARGETS holds its accelerator), refused when there is none."""
    accel = next((e for e in subtarget.isa if is_accel(e)), None)
    if accel is None:
        raise PassGateError(f"{subtarget.name}'s isa ({', '.join(subtarget.isa)}) names no accelerator "
                            f"(pytorchsim_<name>), so no target lowers for it")
    if subtarget.target is None:
        raise PassGateError(f"{subtarget.name}'s accelerator {accel} states no target and no target lists it "
                            f"in SUBTARGETS: they list {', '.join(subtargets())}")
    if subtarget.target not in names():
        raise PassGateError(f"{subtarget.name}'s target {subtarget.target!r} is none the compiler lowers: "
                            f"targets {', '.join(names())}")
    return subtarget.target


def target(subtarget=None):
    """`subtarget`'s target (the machine's, unsaid): its compiler.py's Stage subclass, made once."""
    if subtarget is None:
        subtarget = machine.subtarget()
    return target_of(target_name(subtarget))


def target_of(name):
    """The target called `name`, made once."""
    if name not in _TARGETS:
        _TARGETS[name] = concrete_stage(importlib.import_module(f"{__name__}.{name}.compiler"))()
    return _TARGETS[name]


def accelerator_target_name(subtarget=None):
    """The name of the target of the machine's accelerator (whose SUBTARGETS holds it), which the target-independent
    layers read the dialect of -- the lane reduces they assume -- whichever target a run lowers with."""
    if subtarget is None:
        subtarget = machine.subtarget()
    return subtargets().get(next((e for e in subtarget.isa if is_accel(e)), None)) or target_name(subtarget)


def accelerator_target(subtarget=None):
    """The target of the machine's accelerator (accelerator_target_name)."""
    return target_of(accelerator_target_name(subtarget))


def accelerator_dialect(subtarget=None):
    """The dialect the machine's accelerator target registers: its pytorchsim_<target> module's DIALECT."""
    name = accelerator_target_name(subtarget)
    return importlib.import_module(f"{__name__}.{name}.pytorchsim_{name}").DIALECT


def step(ctx):
    """The target's PASSES over 2-target-independent.mlir into 3-target-specific.mlir."""
    from mlir.ir import Context, Location, Module

    from ...contract.stage_error import StageError
    from ...support.ir_utils import write_atomic
    from ...support.passes import names as pass_names
    from .. import toolchain
    from ..stage import dumps_passes, pass_dir_for, run_passes
    src = ctx.path("2-target-independent.mlir")
    custom = ctx.path(CUSTOM)
    toolchain.ensure_bindings()

    pass_dir = pass_dir_for(ctx, LAYER_DIR)
    subtarget = machine.subtarget()
    try:
        stage = target(subtarget)
    except PassGateError as e:
        raise StageError("target-specific", str(e), artifact=src) from e
    ctx.log(f"[target-specific] PASSES for {subtarget.name} ({', '.join(subtarget.isa)}): "
            + " -> ".join(pass_names(stage.PASSES)))
    mlir_ctx = Context()
    mlir_ctx.allow_unregistered_dialects = True
    with mlir_ctx, Location.unknown():
        with open(src) as f:
            module = Module.parse(f.read())
        run_passes(module, stage.PASSES,
                   dict(subtarget=subtarget, vectorlane=subtarget.vector_lanes, grid=ctx.grid_bound,
                        lmul=machine.ISA_MAX_LMUL, vlen=machine.VLEN_BITS),
                   stage="target-specific", artifact=src, dump_dir=pass_dir,
                   dump=dumps_passes(ctx))
        ctx.module = module
        ctx.log(f"[target-specific] PASSES done ({', '.join(pass_names(stage.PASSES))})")
        stage.run(ctx)
        text = module.operation.get_asm(enable_debug_info=True)
    write_atomic(custom, text)
    if dumps_passes(ctx):
        ctx.log(f"[target-specific] per-pass IR in {pass_dir}/")
    return custom
