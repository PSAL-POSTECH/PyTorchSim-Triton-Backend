"""Stage tog (--tog): what a timing simulator reads instead of running the program, from
3-target-specific.mlir -- the tile-operation-graph (TOG) TOGSim simulates (the T layer: Tog's PASSES -> togsim.mlir,
emit_tog.py -> tog.cpp, tog.so; each pass's IR in passes/tog/ with --dump-passes), every
tile's compute type (tile_types.json), and the one-tile binary gem5 times (instrumented_binary.py ->
codegen/cycle.*, cycle_bin; its two IRs in passes/tog/ with --dump-passes). Where a run may fork, that binary is made
in parallel with the TOG from when the tiles have their ids, and the stage in parallel with codegen: of what codegen
makes it reads kernel.json alone, when it is there (run's `codegen`, the ParallelStage to wait on)."""
import os

from .. import parallel_stage
from ..stage import Stage
from ..common import pytorchsim_extern_to_vcix
from . import llvm_version  # noqa: F401 -- refuses an LLVM the passes are not written against
from . import (
    build_compute_nodes, eliminate_dead_code, erase_data_ops, guard_live_extents, lower_computes,
    lower_runtime_attributes, lower_transfers, lower_waits, verify_reads)


LAYER_DIR = "passes/tog"

CYCLE_FILES = ("codegen/cycle*", "cycle_bin*")
FILES = ("togsim.mlir*", "tog-stamped.mlir*", "tog.*", "tile_types.json", LAYER_DIR, *CYCLE_FILES)
"""What this stage writes besides kernel.json, as globs under the workdir; the one-tile binary's of them."""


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
              lower_transfers, lower_waits, erase_data_ops, verify_reads, eliminate_dead_code, guard_live_extents)

    def run(self, ctx, codegen=None):
        """3-target-specific.mlir -> togsim.mlir -> tog.cpp -> tog.so, tile_types.json, tog-stamped.mlir; the sample tile's cut ->
        the codegen's PASSES -> codegen/cycle.* -> cycle_bin"""
        from . import emit_tog, instrumented_binary
        from .emit_cpp import finish_so
        from ...contract import kernel_object, machine
        from .. import timer
        from ...contract.stage_error import StageError
        from ..stage import dumps_passes, pass_dir_for
        from ..target_specific import CUSTOM, target_name
        if not has_stage():
            raise StageError("tog", f"the TOG is the tpu target's: this run lowers with "
                                    f"{target_name(machine.subtarget())}")
        pending, cycle = [], []
        stamped = ctx.path(emit_tog.STAMPED_MLIR)

        def build_cycle_binary(module=None, builder=None):
            return instrumented_binary.build_cycle_binary(ctx, stamped, module=module, builder=builder)

        def begin_cycle_binary(module, builder):
            if ctx.forks:
                cycle.append(parallel_stage.start(ctx, lambda _: build_cycle_binary(module, builder), CYCLE_FILES))
        pass_dir = pass_dir_for(ctx, LAYER_DIR)
        manifest = None if codegen else kernel_object.read(ctx.workdir)
        try:
            with timer.PROF.step("emit-tog"):
                skeleton = emit_tog.skeleton(
                    ctx.workdir, ctx.path(CUSTOM) if codegen else
                    kernel_object.artifact(ctx.workdir, "target_specific_ir", manifest=manifest),
                    pass_dir, dumps_passes(ctx), begin_cycle_binary)
            if codegen:
                codegen.wait_for_go()
                manifest = kernel_object.read(ctx.workdir)
            with timer.PROF.step("emit-tog"):
                cpp, types = emit_tog.emit_tog(ctx.spec, ctx.workdir, manifest, skeleton, pending)
            elf = parallel_stage.take_or_do(cycle[0] if cycle else None, ctx, build_cycle_binary)
        except BaseException:
            for proc, _, _ in pending:
                proc.kill()
                proc.wait()
            for part in filter(None, cycle):
                part.stop()
            raise
        for started in pending:
            finish_so(started)
        kernel_object.add_artifact(manifest, "cycle_elf", os.path.basename(elf))
        kernel_object.save(ctx.workdir, manifest)
        for made in (cpp, types, elf):
            ctx.log(f"[tog] {made}")
        return cpp


def step(ctx):
    return Tog().run(ctx)


def start_in_parallel(ctx):
    """This stage begun in parallel with codegen, which says go() once kernel.json is written."""
    from .. import timer

    def work(part):
        with timer.PROF.stage("tog"):
            return Tog().run(ctx, codegen=part)
    return parallel_stage.start(ctx, work, FILES)
