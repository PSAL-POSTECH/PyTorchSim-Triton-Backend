"""Stage tog (--tog): what a timing simulator reads instead of running the program, from
3-target-specific.mlir -- the tile-operation-graph (TOG) TOGSim simulates (the T layer: Tog's PASSES -> togsim.mlir,
emit_tog.py -> tog.cpp, tog.so; each pass's IR in passes/tog/ with --dump-passes), every
tile's compute type (tile_types.json), and the one-tile binary gem5 times (instrumented_binary.py ->
codegen/cycle.*, cycle_bin; its two IRs in passes/tog/ with --dump-passes)."""

from ..stage import Stage
from ..common import pytorchsim_extern_to_vcix
from . import llvm_version  # noqa: F401 -- refuses an LLVM the passes are not written against
from . import (
    build_compute_nodes, eliminate_dead_code, guard_live_extents, lower_computes, lower_runtime_attributes,
    lower_transfers, lower_waits, verify_reads)


LAYER_DIR = "passes/tog"


def has_stage():
    """Whether the machine's target has this stage (the tpu target's alone); yes when no machine is named."""
    from ...contract.target import TargetError
    from ...contract import machine
    from ..target_specific import target_name
    try:
        return target_name(machine.subtarget()) == "tpu"
    except TargetError:
        return True


class Tog(Stage):
    PASSES = (pytorchsim_extern_to_vcix, build_compute_nodes, lower_runtime_attributes, lower_computes,
              lower_transfers, lower_waits, eliminate_dead_code, verify_reads, guard_live_extents)

    def run(self, ctx):
        """3-target-specific.mlir -> togsim.mlir -> tog.cpp -> tog.so, tile_types.json, tog-stamped.mlir; the sample tile's cut ->
        the codegen's PASSES -> codegen/cycle.* -> cycle_bin"""
        from . import emit_tog, instrumented_binary
        from ...contract import kernel_object, machine
        from .. import timer
        from ...contract.stage_error import StageError
        from ..stage import dumps_passes, pass_dir_for
        from ..target_specific import target_name
        if not has_stage():
            raise StageError("tog", f"the TOG is the tpu target's: this run lowers with "
                                    f"{target_name(machine.subtarget())}")
        from .emit_cpp import finish_so
        pending = []
        pass_dir = pass_dir_for(ctx, LAYER_DIR)
        manifest = kernel_object.read(ctx.workdir)
        with timer.PROF.step("emit-tog"):
            cpp, types = emit_tog.emit_tog(ctx.spec, ctx.workdir, manifest, pending, pass_dir, dumps_passes(ctx))
        try:
            elf = instrumented_binary.build_cycle_binary(ctx, manifest)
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


def step(ctx):
    return Tog().run(ctx)
