"""Step codegen: 3-target-specific.mlir -> the codegen's PASSES -> 4-codegen.mlir -> codegen/<kernel>.elf (or the
host's executable) and kernel.json. What depends on the ISA, the memory model and the runtime is one directory each, as
targets/ does for the accelerator (codegen/<name>/, its Stage subclass in compiler.py); a run's codegen is its
target's (CODEGEN). This package names none."""
import importlib
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODEGENS = {}

KERNEL_LL = "codegen/kernel.ll"
"""The kernel module's LLVM IR, under the workdir."""


def names():
    """Every codegen: each directory here that is a package."""
    return tuple(sorted(n for n in os.listdir(_HERE) if os.path.isfile(os.path.join(_HERE, n, "__init__.py"))))


def codegen(subtarget=None):
    """The codegen of `subtarget`'s target (the machine's, unsaid): its compiler.py's Stage subclass, made once."""
    from ..target_specific import target
    return codegen_of(target(subtarget).CODEGEN)


def codegen_of(name):
    """The codegen called `name`, made once."""
    if name not in names():
        from ...contract.target import PassGateError
        raise PassGateError(f"target {name!r}'s codegen is none the compiler builds: codegens {', '.join(names())}")
    if name not in _CODEGENS:
        from ..stage import concrete_stage
        _CODEGENS[name] = concrete_stage(importlib.import_module(f"{__name__}.{name}.compiler"))()
    return _CODEGENS[name]


def lower_module(module, *, subtarget, timing=False, checked=True, log=None, lap=None, artifact=None,
                 dump_dir=None, dump=False):
    """The codegen's PASSES over `module` in place, in the context it was made in. timing=True erases the DMA and
    the runtime attribute records, for the one-tile binary gem5 times; `log(line)` takes what a pass reports;
    checked=False skips the checks, for a cut of a kernel whose own codegen step ran them; `lap(name)` times a
    step that writes no dump. {pass: what it returned}."""
    from ..stage import lapper, run_passes
    from ...support.scratchpad_arguments import argument_slots, shared_slots
    lap = lap or lapper()
    slots = {name: layout.rows_per_lane for name, layout in argument_slots(module).items()}
    return run_passes(module, codegen(subtarget).PASSES,
                      dict(timing=timing, vectorlane=subtarget.vector_lanes, subtarget=subtarget,
                           dump=(lambda name, _: lap(name)) if dump_dir else None, log=log, checked=checked,
                           lap=lap, slots=slots, shared=shared_slots(module)),
                      stage="codegen", artifact=artifact, dump_dir=dump_dir,
                      dump=dump, lap=lap)


def write_lowered(path, module):
    """`module`, the LLVM-dialect module, written to `path` for the tools that read a file."""
    from ...support.ir_utils import module_facts
    with open(path, "w") as f:
        f.write(module.operation.get_asm(enable_debug_info=True))
    module_facts(path, module)


def write_llvm_ir(ctx, module, path):
    """`module`, the LLVM-dialect module, as LLVM IR at `path`, said on ctx.llvm_ir; not when LLVM's translation
    refuses it: the build then runs mlir-translate on its file, for the failure that names."""
    from mlir.dialects import llvm
    ctx.llvm_ir = None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        text = llvm.translate_module_to_llvmir(module.operation)
    except Exception:  # noqa: BLE001
        return
    with open(path, "w") as f:
        f.write(text)
    ctx.llvm_ir = path
    ctx.log(f"[codegen] LLVM IR translated in place: {path}")


def lower_file(in_path, out_path, **kw):
    """The codegen's PASSES over the module at `in_path`, written to `out_path`: for a caller with only the files."""
    from mlir.ir import Context, Location, Module
    ctx = Context()
    ctx.allow_unregistered_dialects = True
    with ctx, Location.unknown():
        with open(in_path) as f:
            module = Module.parse(f.read())
        got = lower_module(module, artifact=in_path, **kw)
        write_lowered(out_path, module)
    return got


def lower(ctx):
    """3-target-specific.mlir through the codegen's PASSES into 4-codegen.mlir, nothing but its DIALECTS; with
    ctx.dump_passes each pass's IR goes to passes/4-codegen-<name>/NN-<pass>."""
    from mlir.ir import Context, Location, Module

    from .. import toolchain
    from ...contract import machine
    from ...contract.stage_error import StageError
    from ..stage import dumps_passes, lapper, pass_dir_for
    from ..target_specific import CUSTOM, LOWERED
    from ...support.ir_utils import ops_held

    src, out = ctx.path(CUSTOM), ctx.path(LOWERED)
    toolchain.ensure_bindings()
    subtarget = machine.subtarget()
    cg = codegen(subtarget)
    llvm_dir = pass_dir_for(ctx, f"passes/4-codegen-{type(cg).__module__.split('.')[-2]}")
    mlir_ctx = Context()
    mlir_ctx.allow_unregistered_dialects = True
    with mlir_ctx, Location.unknown():
        with open(src) as f:
            module = Module.parse(f.read())
        lower_module(module, subtarget=subtarget, log=ctx.log, lap=lapper(), artifact=src,
                     dump_dir=llvm_dir, dump=dumps_passes(ctx))
        residue = sorted({name.split(".")[0] for name in ops_held(module)} - set(cg.DIALECTS))
        write_lowered(out, module)
        if not residue:
            write_llvm_ir(ctx, module, ctx.path(KERNEL_LL))
    if dumps_passes(ctx):
        ctx.log(f"[codegen] per-pass IR in {llvm_dir}/")
    ctx.log("[codegen] standard lowering to LLVM dialect done")
    if residue:
        raise StageError("codegen", f"non-LLVM dialects survive lowering: {residue}", artifact=out)


def step(ctx):
    lower(ctx)
    return codegen().run(ctx)
