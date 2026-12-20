"""Stage tog (--tog): what a timing simulator reads instead of running the program, from
3-target-specific.mlir -- the tile-operation-graph (TOG) TOGSim simulates (emit_tog.py -> tog.so), every
tile's compute type (tile_types.json), and the one-tile binary gem5 times (cycle_binary.py ->
tog/3-target-specific.sample.mlir, tog/4-codegen.sample.mlir, codegen/cycle.*, cycle_bin)."""
from . import llvm_version  # noqa: F401 -- refuses an LLVM the passes are not written against


def recipe():
    return ["3-target-specific.mlir -> tog.cpp -> tog.so, tile_types.json",
            "3-target-specific.mlir -> tog/3-target-specific.sample.mlir -> tog/4-codegen.sample.mlir -> codegen/cycle.* -> cycle_bin"]


def run(ctx):
    from . import cycle_binary, emit_tog
    from ..driver import machine, timer
    from ..driver.stage import StageError
    from ..targets import target_name
    if target_name(machine.subtarget()) != "tpu":
        raise StageError("tog", f"the TOG is the tpu target's: this run lowers with {target_name(machine.subtarget())}")
    from .lower_to_emitc import finish_so
    pending = []
    with timer.PROF.step("emit-tog"):
        cpp, types = emit_tog.emit_tog(ctx.spec, ctx.workdir, pending)
    try:
        elf = cycle_binary.build_cycle_binary(ctx)
    except BaseException:
        for proc, _, _ in pending:
            proc.kill()
            proc.wait()
        raise
    for started in pending:
        finish_so(started)
    for made in (cpp, types, elf):
        ctx.log(f"[tog] {made}")
    return cpp
