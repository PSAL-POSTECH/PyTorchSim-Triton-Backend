"""pytorchsim-triton-compiler -- compile a Triton kernel for the PyTorchSim NPU: the RISC-V ELF QEMU
runs and, with --tog, the tile-operation-graph (TOG) TOGSim simulates. Running them is the caller's --
PyTorchSim, or tests/pytorchsim-compile."""
import argparse
import faulthandler
import json
import os
import sys

sys.stdout.reconfigure(line_buffering=True)
faulthandler.enable()
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

from .pipeline import target_specific as targets, toolchain
from .contract import machine
from . import pipeline as compiler
from .pipeline.parallel_stage import may_fork
from .contract import failure
from .contract import target as _target
from .contract.kernel_spec import load_spec


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = parser()
    return run(ap, ap.parse_args(argv))


def parser():
    """The driver's arguments. tests/pytorchsim-compile adds its own to the same parser."""
    ap = argparse.ArgumentParser(prog="pytorchsim-triton-compiler", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kernel", nargs="?",
                    help="kernel file, or 'doctor' or 'target <name|path>' "
                         "(subcommands spelled here, so the stage flags do not apply to them)")
    ap.add_argument("machine", nargs="?",
                    help="after 'target': a machine's name ($TOGSIM_DIR/configs/<name>.yml) or a path")
    names = list(dict.fromkeys(list(compiler.STAGES) + compiler.steps()))
    ap.add_argument("--from", dest="from_stage", default="triton-compile", choices=names)
    ap.add_argument("--to", dest="to_stage", default=None, choices=names)
    ap.add_argument("--workdir", default=None,
                    help="where the artifacts go (default: ./work/<kernel name>)")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--breakdown", action="store_true",
                    help="print where the wall clock went: stage, pass, tool")
    ap.add_argument("--dump-passes", action="store_true",
                    help="write each pass's IR to passes/<layer>/ (also "
                         "$PYTORCHSIM_COMPILE_DUMP_PASSES=1); off, only a spec whose expect_ir reads "
                         "one writes them")
    ap.add_argument("--target", default=None, choices=targets.names(),
                    help="the target to lower with, over the machine file's `target`; its codegen builds the "
                         "result (tpu: riscv, the default)")
    ap.add_argument("--tog", action="store_true",
                    help="also emit the tile-operation-graph (TOG) TOGSim simulates, C++ and .so")
    ap.add_argument("--list-stages", action="store_true",
                    help="print the stages and steps this build has, then exit")
    return ap


def run(ap, args):
    """Act on parsed arguments: list the stages, run doctor or target, or compile. Every subcommand is
    decided here, so a driver that extends parser() and calls run() has them all."""
    if args.list_stages:
        if getattr(args, "target", None):
            try:
                machine.choose(args.target)
            except _target.TargetError:
                pass
        _list_stages()
        return 0

    if args.kernel is None:
        ap.print_usage(sys.stderr)
        print(f"{ap.prog}: give a kernel file, or 'doctor', or 'target <name|path>'",
              file=sys.stderr)
        return 2

    if args.kernel == "target":
        if args.machine is None:
            ap.error("target needs a machine's name or path")
        return target(args.machine)

    if args.machine is not None:
        ap.error(f"unrecognized arguments: {args.machine}")

    if args.kernel == "doctor":
        return 0 if toolchain.doctor() else 1

    if not os.path.exists(args.kernel):
        print(f"no such kernel file: {args.kernel}", file=sys.stderr)
        return 2

    if getattr(args, "target", None):
        machine.choose(args.target)

    if getattr(args, "dump_passes", False):
        from .pipeline.stage import DUMP_PASSES_ENV
        os.environ[DUMP_PASSES_ENV] = "1"

    if args.workdir:
        failure.clear(args.workdir)
    spec = load_spec(args.kernel)
    workdir = args.workdir or os.path.join(os.getcwd(), "work", spec.name)

    ok = compiler.run(spec, args.kernel, workdir,
                      from_stage=args.from_stage, to_stage=args.to_stage,
                      verbose=args.verbose, breakdown=args.breakdown,
                      tog=args.tog, forks=may_fork())
    return 0 if ok else 1


def _list_stages():
    def show(name, indent):
        print(f"{indent}{name:<17} {compiler.STAGE_DESC[name]}")
        if name in compiler.STAGE_MODULE:
            stage = compiler.stage_class(name)
            pad = f"{' ' * len(indent)}{'':<17}   "
            if stage is None:
                print(f"{pad}<the passes of the machine's stage>   (no machine named)")
                return
            from .support.passes import names
            if stage.PASSES:
                print(f"{pad}{' -> '.join(names(stage.PASSES))}")
            if stage.run.__doc__:
                print(f"{pad}{' '.join(stage.run.__doc__.split())}")

    for i, s in enumerate(compiler.STAGES, 1):
        show(s, f"  {i}. ")
        for step in compiler.STEPS_OF.get(s, []):
            show(step, "       ")
    from .pipeline import tog as togsim
    shown = [s for s in compiler.TOG_STAGES if s != "tog" or togsim.has_stage()]
    if shown:
        print("  with --tog, after binary:")
    for s in shown:
        show(s, "       ")


def target(machine):
    """`target <name|path>`: what the compiler reads of that machine file, as JSON."""
    try:
        t = _target.load(machine)
    except (_target.TargetError, OSError) as e:
        print(f"target: {e}", file=sys.stderr)
        return 1
    print(json.dumps(dict(t.as_dict(), name=t.name, path=t.file), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
