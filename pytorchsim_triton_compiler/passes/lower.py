"""Step target-specific: 2-target-independent.mlir -> the target's PASSES (vector widths, its lowering, the checks
of what it left) -> 3-target-specific.mlir, the IR the TOG reads; with ctx.dump_passes each pass's IR goes to
passes/3-target-specific/NN-<name>."""
from .. import toolchain
from ..contract import machine
from ..contract.stage_error import StageError
from ..contract.target import PassGateError
from ..driver.stage import dumps_passes, pass_dir_for, run_passes
from ..targets import target
from . import names
from .utils.ir_utils import write_atomic

LAYER_DIR = "passes/3-target-specific"
CUSTOM = "3-target-specific.mlir"
LOWERED = "4-codegen.mlir"


def step(ctx):
    """The target's PASSES over 2-target-independent.mlir into 3-target-specific.mlir."""
    from mlir.ir import Context, Location, Module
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
            + " -> ".join(names(stage.PASSES)))
    mlir_ctx = Context()
    mlir_ctx.allow_unregistered_dialects = True
    with mlir_ctx, Location.unknown():
        with open(src) as f:
            module = Module.parse(f.read())
        run_passes(module, stage.PASSES,
                   dict(subtarget=subtarget, vectorlane=subtarget.vector_lanes, grid=ctx.grid_bound,
                        lmul=machine.ISA_MAX_LMUL, vlen=machine.VLEN_BITS),
                   stage="target-specific", artifact=src, forbids_extra=ctx.spec.extra, dump_dir=pass_dir,
                   dump=dumps_passes(ctx))
        ctx.module = module
        ctx.log(f"[target-specific] PASSES done ({', '.join(names(stage.PASSES))})")
        stage.run(ctx)
        text = module.operation.get_asm(enable_debug_info=True)
    write_atomic(custom, text)
    if dumps_passes(ctx):
        ctx.log(f"[target-specific] per-pass IR in {pass_dir}/")
    return custom
