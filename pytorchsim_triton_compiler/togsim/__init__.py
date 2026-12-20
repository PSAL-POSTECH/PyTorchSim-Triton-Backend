"""Stage tog (--tog): what a timing simulator reads instead of running the program, from
3-target-specific.mlir -- the tile-operation-graph (TOG) TOGSim simulates (the T layer, pipeline.py -> togsim.mlir,
emit_tog.py -> tog.cpp, tog.so; each pass's IR in passes/tog/ with --dump-passes), every
tile's compute type (tile_types.json), and the one-tile binary gem5 times (cycle_binary.py ->
codegen/cycle.*, cycle_bin; its two IRs in passes/tog/ with --dump-passes)."""
import os

from . import llvm_version  # noqa: F401 -- refuses an LLVM the passes are not written against


LAYER_DIR = "passes/tog"


def recipe():
    from ..passes import names
    from .pipeline import TO_TOG
    return ["3-target-specific.mlir -> " + " -> ".join(names(TO_TOG)) + " -> togsim.mlir -> tog.cpp -> tog.so, tile_types.json",
            "3-target-specific.mlir -> the sample tile's cut -> TO_LLVM -> codegen/cycle.mlir -> codegen/cycle.* -> cycle_bin"]


def has_stage():
    """Whether the machine's target has this stage (the tpu target's alone); yes when no machine is named."""
    from ..contract.target import TargetError
    from ..contract import machine
    from ..targets import target_name
    try:
        return target_name(machine.subtarget()) == "tpu"
    except TargetError:
        return True


def run(ctx):
    from . import cycle_binary, emit_tog
    from ..contract import kernel_object, machine
    from ..driver import timer
    from ..contract.stage_error import StageError
    from ..driver.stage import dumps_passes
    from ..passes.lower import pass_dir_for
    from ..targets import target_name
    if not has_stage():
        raise StageError("tog", f"the TOG is the tpu target's: this run lowers with {target_name(machine.subtarget())}")
    from .lower_to_emitc import finish_so
    pending = []
    pass_dir = pass_dir_for(ctx, LAYER_DIR)

    def emit(stem, module):
        if dumps_passes(ctx):
            with open(os.path.join(pass_dir, f"{stem}.mlir"), "w") as f:
                f.write(str(module))

    manifest = kernel_object.read(ctx.workdir)
    with timer.PROF.step("emit-tog"):
        cpp, types = emit_tog.emit_tog(ctx.spec, ctx.workdir, manifest, pending, emit)
    try:
        elf = cycle_binary.build_cycle_binary(ctx, manifest)
    except BaseException:
        for proc, _, _ in pending:
            proc.kill()
            proc.wait()
        raise
    for started in pending:
        finish_so(started)
    kernel_object.save(ctx.workdir, manifest)
    for made in (cpp, types, elf):
        ctx.log(f"[tog] {made}")
    return cpp
