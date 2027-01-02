"""Build the gem5 cycle-sampling binary out of a marker-annotated kernel."""
import os
import sys

from ...contract import machine
from ...contract import kernel_object
from .. import timer
from ..stage import Ctx
from ..codegen.riscv.build import build_elf

LOWERED_MLIR = "codegen/cycle.mlir"
SAMPLE_DUMP = "passes/tog/instrumented-3-target-specific.mlir"
LOWERED_DUMP = "passes/tog/instrumented-4-codegen.mlir"
CYCLE_BIN = "cycle_bin"

FILENAME = "timing-cycle.json"


def build_cycle_binary(ctx, stamped, out=CYCLE_BIN, module=None, builder=None):
    """Lower the marker-annotated sample IR, in file `stamped`, to a gem5-runnable binary: the post-vcix IR cut to one
    sample tile, then the codegen's PASSES with the DMA erased (both in memory, each IR written to
    passes/tog/ with pass dumps on), then the codegen step's build_elf. `module`: what `stamped` holds, already read,
    which a forked process may cut, and `builder` its TogBuilder."""
    from mlir.ir import Context, Location, Module

    from ..codegen import lower_module, write_llvm_ir, write_lowered
    from ..stage import dumps_passes
    from ...support.ir_utils import module_facts

    from .tog_builder import build_tog_and_mutate

    os.makedirs(ctx.path("codegen"), exist_ok=True)
    lowered, ll = ctx.path(LOWERED_MLIR), ctx.path("codegen/cycle.ll")

    def dump(path, module):
        if dumps_passes(ctx):
            os.makedirs(os.path.dirname(ctx.path(path)), exist_ok=True)
            with open(ctx.path(path), "w") as fh:
                fh.write(str(module))

    mlir_ctx = module.context if module else Context()
    mlir_ctx.allow_unregistered_dialects = True
    with mlir_ctx, Location.unknown():
        with timer.PROF.step("sample-ir"):
            if module is None:
                with open(stamped) as fh:
                    module = Module.parse(fh.read())
            build_tog_and_mutate(module, builder)
            dump(SAMPLE_DUMP, module)
        with timer.PROF.step("sample-lower"):
            lower_module(module, timing=True, subtarget=machine.subtarget(), checked=False)
            dump(LOWERED_DUMP, module)
            write_llvm_ir(ctx, module, ll)
            if ctx.llvm_ir:
                module_facts(lowered, module)
            else:
                write_lowered(lowered, module)
    elf, _ = build_elf(
        ctx, "cycle", "cycle",
        lowered=lowered,
        ll=ll,
        obj=ctx.path("codegen/cycle.o"),
        wrap_c=ctx.path("codegen/cycle-wrapper.c"),
        elf=ctx.path(out),
        single_program=True)
    return elf


def main(argv):
    """Command line: build the cycle binary for one spec, and time the build."""
    import argparse

    from ...contract.kernel_spec import load_spec

    ap = argparse.ArgumentParser(prog="pytorchsim_triton_compiler.pipeline.tog.instrumented_binary", description=__doc__)
    ap.add_argument("spec", help="kernel spec .py")
    ap.add_argument("workdir")
    ap.add_argument("--out", default=CYCLE_BIN)
    args = ap.parse_args(argv[1:])

    spec = load_spec(args.spec)
    timer.PROF.label = spec.name
    try:
        with timer.PROF.stage("cycle-binary"):
            manifest = kernel_object.read(args.workdir)
            elf = build_cycle_binary(Ctx(spec, args.spec, args.workdir),
                                     kernel_object.artifact(args.workdir, "stamped_ir", manifest=manifest), out=args.out)
            print(elf)
            kernel_object.add_artifact(manifest, "cycle_elf", os.path.basename(elf))
            kernel_object.save(args.workdir, manifest)
    finally:
        timer.PROF.write(os.path.join(os.path.abspath(args.workdir), FILENAME))
        if timer.want_report():
            print(timer.PROF.report())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
