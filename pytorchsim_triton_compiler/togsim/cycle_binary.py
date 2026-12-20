"""Build the gem5 cycle-sampling binary out of a marker-annotated kernel."""
import os
import sys

from ..contract import machine
from ..contract import kernel_object
from ..driver import timer
from ..driver.stage import Ctx
from ..codegen.riscv.build import build_elf

LOWERED_MLIR = "codegen/cycle.mlir"
SAMPLE_DUMP = "passes/tog/instrumented-3-target-specific.mlir"
LOWERED_DUMP = "passes/tog/instrumented-4-codegen.mlir"
CYCLE_BIN = "cycle_bin"

FILENAME = "timing-cycle.json"


def build_cycle_binary(ctx, manifest, out=CYCLE_BIN):
    """Lower the marker-annotated sample IR to a gem5-runnable binary: the post-vcix IR cut to one
    sample tile, then the codegen's TO_LLVM with the DMA erased (both in memory, each IR written to
    passes/tog/ with pass dumps on), then the codegen step's build_elf."""
    from mlir.ir import Context, Location, Module

    from ..driver.stage import dumps_passes
    from ..passes.lower import lower_to_llvm, write_lowered

    from .build_tog import build_tog_and_mutate

    os.makedirs(ctx.path("codegen"), exist_ok=True)
    lowered = ctx.path(LOWERED_MLIR)

    def dump(path, module):
        if dumps_passes(ctx):
            os.makedirs(os.path.dirname(ctx.path(path)), exist_ok=True)
            with open(ctx.path(path), "w") as fh:
                fh.write(str(module))

    mlir_ctx = Context()
    mlir_ctx.allow_unregistered_dialects = True
    with mlir_ctx, Location.unknown():
        with timer.PROF.step("sample-ir"):
            with open(kernel_object.artifact(ctx.workdir, "target_specific_ir", manifest=manifest)) as fh:
                module = Module.parse(fh.read())
            build_tog_and_mutate(module)
            dump(SAMPLE_DUMP, module)
        with timer.PROF.step("sample-lower"):
            lower_to_llvm(module, timing=True, subtarget=machine.subtarget(), checked=False)
            write_lowered(lowered, module)
            dump(LOWERED_DUMP, module)
    elf, _ = build_elf(
        ctx, "cycle", "cycle",
        lowered=lowered,
        ll=ctx.path("codegen/cycle.ll"),
        obj=ctx.path("codegen/cycle.o"),
        asm=ctx.path("codegen/cycle.s"),
        wrap_c=ctx.path("codegen/cycle-wrapper.c"),
        elf=ctx.path(out),
        single_program=True)
    kernel_object.add_artifact(manifest, "cycle_elf", os.path.basename(elf))
    return elf


def main(argv):
    """Command line: build the cycle binary for one spec, and time the build."""
    import argparse

    from ..contract.kernel_spec import load_spec

    ap = argparse.ArgumentParser(prog="pytorchsim_triton_compiler.togsim.cycle_binary", description=__doc__)
    ap.add_argument("spec", help="kernel spec .py")
    ap.add_argument("workdir")
    ap.add_argument("--out", default=CYCLE_BIN)
    args = ap.parse_args(argv[1:])

    spec = load_spec(args.spec)
    timer.PROF.label = spec.name
    try:
        with timer.PROF.stage("cycle-binary"):
            manifest = kernel_object.read(args.workdir)
            print(build_cycle_binary(Ctx(spec, args.spec, args.workdir), manifest,
                                     out=args.out))
            kernel_object.save(args.workdir, manifest)
    finally:
        timer.PROF.write(os.path.join(os.path.abspath(args.workdir), FILENAME))
        if timer.want_report():
            print(timer.PROF.report())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
