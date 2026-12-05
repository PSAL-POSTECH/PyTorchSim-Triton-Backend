"""Build the gem5 cycle-sampling binary out of a marker-annotated kernel."""
import os
import sys

from ..driver import machine
from ..contract import kernel_object
from ..driver import timer
from ..driver.stage import Ctx
from ..codegen.riscv.build import build_elf

SAMPLE_MLIR = "09-sample.mlir"
CYCLE_BIN = "cycle_bin"

FILENAME = "timing-cycle.json"


def build_cycle_binary(ctx, sample=SAMPLE_MLIR, out=CYCLE_BIN):
    """Lower the marker-annotated sample IR to a gem5-runnable binary: the post-vcix IR cut to one
    sample tile, then lower's TO_LLVM with the DMA erased, then binary's build_elf."""
    from ..passes.lower import to_llvm

    from .build_tog import run_tog

    src = ctx.path(sample)

    with timer.PROF.step("sample-ir"):
        run_tog(kernel_object.artifact(ctx.workdir, "post_vcix_ir"), src)

    lowered = ctx.path("10-sample-lowered.mlir")
    with timer.PROF.step("sample-lower"):
        to_llvm(src, lowered, timing=True, subtarget=machine.subtarget(), checked=False)
    _same_widths_as_the_elf(ctx, lowered)
    elf, _ = build_elf(
        ctx, "cycle", "cycle",
        lowered=lowered,
        ll=ctx.path("11-cycle.ll"),
        obj=ctx.path("11-cycle.o"),
        asm=ctx.path("11-cycle.s"),
        wrap_c=ctx.path("11-cycle-wrapper.c"),
        elf=ctx.path(out),
        single_program=True)
    kernel_object.add_artifact(ctx.workdir, "cycle_elf", os.path.basename(elf))
    return elf


def _same_widths_as_the_elf(ctx, lowered):
    """The cycle binary's widths against those the kernel object's ELF was built at; refused by name
    where they differ: gem5 would time a tile QEMU never ran."""
    from ..passes import widths
    from ..driver.stage import StageError
    try:
        widths.refuse_unless_same({"the kernel object's ELF": kernel_object.read(ctx.workdir).get("widths"),
                                   "10-sample-lowered.mlir (the cycle binary's)": widths.read(lowered)})
    except widths.WidthsDiffer as e:
        raise StageError("cycle", str(e), artifact=lowered) from e


def main(argv):
    """Command line: build the cycle binary for one spec, and time the build."""
    import argparse

    from ..contract.kernel_spec import load_spec

    ap = argparse.ArgumentParser(prog="pytorchsim_triton_compiler.togsim.cycle_binary", description=__doc__)
    ap.add_argument("spec", help="kernel spec .py")
    ap.add_argument("workdir")
    ap.add_argument("--sample", default=SAMPLE_MLIR)
    ap.add_argument("--out", default=CYCLE_BIN)
    args = ap.parse_args(argv[1:])

    spec = load_spec(args.spec)
    timer.PROF.label = spec.name
    try:
        with timer.PROF.stage("cycle-binary"):
            print(build_cycle_binary(Ctx(spec, args.spec, args.workdir),
                                     sample=args.sample, out=args.out))
    finally:
        timer.PROF.write(os.path.join(os.path.abspath(args.workdir), FILENAME))
        if timer.want_report():
            print(timer.PROF.report())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
