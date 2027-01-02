"""Stage triton-compile: a kernel file's SPEC -> 1-frontend.mlir, the tensor IR pytorchsim-compile
reads, on Triton with the pytorchsim extension plugged in (setup/triton.sh builds it). Each step's IR but the
last is in passes/1-frontend/ as NN-<name>.mlir:

  01-ttir         the Triton frontend, where an atomic is refused, each scratchpad argument's memory, sizes and
                  strides stated on the function (annotate_arguments)
  02-ttclean      the no-ops nothing below can parse erased, each tensor tt.assert made a scalar one (a plugin pass)
  03..06, then 1-frontend.mlir
                  STEPS: TTGIR with every layout decided, lowered to linalg/memref with every
                  encoding carried down, the layouts regularized

Frontend.run(ctx) is the stage. It runs this same file as a worker in a process of its own -- libtriton
carries an MLIR of its own, and beside the bindings' one the dialect registries cross -- and then
checks, on the bindings' side, that 06-linalg kept a layout on every tile."""
import json
import os
import sys

if __name__ == "__main__":
    import gc
    gc.disable()        # the worker ends in seconds, and most of them make the modules of torch, which all live on
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from pytorchsim_triton_compiler.pipeline.stage import Stage  # noqa: E402

PASS_DIR = "passes/1-frontend"
ARTIFACTS = tuple(f"{PASS_DIR}/{n}.mlir" for n in ("01-ttir", "02-ttclean", "03-ttgir", "04-anchored",
                                                   "05-layouts", "06-linalg")) + ("1-frontend.mlir",)

TTIR_OPTIONS = {
    "supported_fp8_dtypes": ("fp8e5", "fp8e4nv", "fp8e4b8", "fp8e4b15", "fp8e5b16"),
}

TTGIR_TARGET = "pytorchsim:0"

TO_LINALG = ("triton-to-structured{split-stepped-axes=true},cse,canonicalize,remove-dead-values,"
             "canonicalize,triton-to-unstructured,"
             "triton-arith-to-linalg{tensor-ptr-to-linalg=true transpose-reduce-to-rank0=false},"
             "triton-ptr-to-memref,triton-to-ptr,canonicalize,cse")

NOOPS = ("llvm.intr.assume", "ttg.barrier")

ATOMICS = ("tt.atomic_rmw", "tt.atomic_cas")


def drop_noops(module, ctx):
    """Erase every NOOPS op of `module` in place, through the plugin's pass; how many went."""
    from triton._C.libtriton import ir, passes
    found = []
    module.walk(lambda op: found.append(op.get_name()) if op.get_name() in NOOPS else None)
    if found:
        pm = ir.pass_manager(ctx)
        passes.plugin.drop_ops(pm, list(NOOPS))
        pm.run(module, "drop_noops")
    return len(found)


def reduce_tensor_asserts(module, ctx):
    """Make each tt.assert of a tensor i1 the assert of one i1 (the plugin's pytorchsim-reduce-tensor-assert)."""
    from triton._C.libtriton import ir, passes
    pm = ir.pass_manager(ctx)
    passes.plugin.reduce_tensor_assert(pm)
    pm.run(module, "reduce_tensor_assert")


def argument_attributes(args):
    """The attributes of each of `args`' parameter: its tensor's sizes, strides and readers, and of one the scratchpad
    holds the memory, whether its layout is assigned, the earlier argument that is the same tensor, and the lengths and
    steps of its dimension over the lanes and of its rows that lie together, by which every stage lowers its accesses.
    "" on a target that is not the machine's accelerator's: it has no scratchpad, and takes every tensor from a launch's
    image."""
    from ...contract import machine
    from ...contract.kernel_spec import SCRATCHPAD
    from ..target_specific import accelerator_target_name, target_name
    subtarget = machine.subtarget()
    if target_name(subtarget) != accelerator_target_name(subtarget):
        return [""] * len(args)
    ints = lambda v: "array<i64: %s>" % ", ".join(map(str, v)) if len(v) else "array<i64>"

    def stated(a):
        attrs = {"sizes": ints(a.sizes), "strides": ints(a.strides)}
        if a.readers:
            flat = lambda steps: ints([x for step in steps for x in step])
            attrs["readers"] = "[%s]" % ", ".join(
                "[%s]" % ", ".join([flat(r["loops"]), flat(r["reduced"]), *([ints([r["lanes"]])] if "lanes" in r else [])])
                for r in a.readers)
        if a.memory == SCRATCHPAD:
            at = a.layout(subtarget.vector_lanes)
            attrs.update(memory='"%s"' % a.memory, assigned=str(a.assigned).lower(),
                         lane_dimension=ints((at.columns, at.step, at.run_rows, at.inner_step)))
            if a.same_as is not None:
                attrs["same_as"] = f"{a.same_as} : i64"
        return "{%s}" % ", ".join(f"pytorchsim.{name} = {value}" for name, value in attrs.items())
    return [stated(a) for a in args]


def annotate_arguments(module, ctx, stated):
    """State `stated`, argument_attributes' answer, on the parameters of `module`'s function."""
    from triton._C.libtriton import ir, passes
    if any(stated):
        pm = ir.pass_manager(ctx)
        passes.plugin.annotate_arguments(pm, stated)
        pm.run(module, "annotate_arguments")


def refuse_atomics(module):
    """Refuse `module` if it holds an atomic: they are refused by decision, before any lowering
    meets one (a tt.descriptor_reduce is a tt.atomic_rmw by now, make_ttir rewrote it)."""
    from pytorchsim_triton_compiler.contract.stop import Reason, Refused
    found = set()
    module.walk(lambda op: found.add(op.get_name()) if op.get_name() in ATOMICS else None)
    if found:
        raise Refused(Reason.ATOMICS,
                      f"{', '.join(sorted(found))} in passes/1-frontend/01-ttir.mlir: atomics are refused on this "
                      f"backend, and that is a decision rather than a lowering still missing")


def op_counts(path, ctx):
    """Op name -> count over the module at `path`, parsed by this Triton."""
    from collections import Counter
    from triton._C.libtriton import ir
    counts = Counter()
    ir.parse_mlir_module(path, ctx).walk(lambda op: counts.update([op.get_name()]))
    return dict(counts)


def emit_ttir(spec):
    """`spec`'s Triton IR as a module and its context: the file spec.ttir names, or the kernel traced."""
    from triton.compiler.compiler import ASTSource, make_backend
    from triton.backends.compiler import GPUTarget
    from triton._C.libtriton import ir

    if spec.ttir:
        ctx = ir.context()
        ir.load_dialects(ctx)
        make_backend(GPUTarget("cpu", 0, 0)).load_dialects(ctx)
        return ir.parse_mlir_module(spec.ttir, ctx), ctx

    fn = spec.kernel()

    src = ASTSource(fn=fn, signature=spec.signature, constexprs=spec.constexprs)

    target = GPUTarget("cpu", 0, 0)
    backend = make_backend(target)

    ttir_options = dict(TTIR_OPTIONS)
    ttir_options.update(spec.extra.get("ttir_options", {}))
    opts = backend.parse_options(ttir_options)

    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)

    module = src.make_ir(target, opts,
                         backend.get_codegen_implementation(opts),
                         backend.get_module_map(),
                         ctx)

    backend.make_ttir(module, {}, opts)
    return module, ctx


def anchor_options():
    """The anchor's target option: the target's dialect, by which the plugin finds the reduces the target
    lane-reduces (dialect/src/targets.cmake FOLDS); built here and handed to the worker."""
    from ..target_specific import accelerator_dialect
    return "target=%s" % accelerator_dialect()


def _convert(pm, passes, lanes, **_):
    passes.plugin.pipeline(pm, ["pytorchsim-convert-triton-to-tritongpu{target=%s num-warps=1 "
                                "threads-per-warp=%d num-ctas=1}" % (TTGIR_TARGET, lanes)])


def _anchor(pm, passes, lanes, anchor):
    from pytorchsim_triton_compiler.contract import machine
    passes.plugin.pipeline(pm, ["tritongpu-pytorchsim-anchor-layouts{group-bits=%d %s}"
                                % (machine.VLEN_BITS * machine.ISA_MAX_LMUL, anchor)])


def _propagate(pm, passes, lanes, **_):
    passes.plugin.remove_layout_conversions(pm)
    passes.plugin.strip_pins(pm)
    passes.common.add_canonicalizer(pm)
    passes.common.add_cse(pm)


def _to_linalg(pm, passes, lanes, **_):
    passes.plugin.pipeline(pm, [TO_LINALG])


def _regularize(pm, passes, lanes, **_):
    passes.plugin.pipeline(pm, ["tritongpu-pytorchsim-regularize-layouts"])


STEPS = [
    (ARTIFACTS[2], _convert, "pytorchsim-convert-triton-to-tritongpu"),
    (ARTIFACTS[3], _anchor, "tritongpu-pytorchsim-anchor-layouts"),
    (ARTIFACTS[4], _propagate, "remove-layout-conversions, strip-pins, canonicalize, cse"),
    (ARTIFACTS[5], _to_linalg, "triton-to-structured .. triton-to-ptr (TO_LINALG)"),
    (ARTIFACTS[6], _regularize, "tritongpu-pytorchsim-regularize-layouts"),
]


class Frontend(Stage):
    PASSES = ()

    def run(self, ctx):
        """the Triton frontend -> 01-ttir, the no-ops dropped -> 02-ttclean, then each of STEPS (TTGIR, the layouts,
        linalg, regularized layouts) -> 1-frontend.mlir"""
        from ...contract import machine
        from .. import toolchain
        from ...contract import stop
        from ...contract.stage_error import StageError, TritonPassFailed, WorkerRefused
        from ..stage import run_tool
        stop.clear(ctx.workdir)
        cmd = [sys.executable, os.path.abspath(__file__), ctx.kernel_path, machine.VECTORLANE_SIZE,
               ctx.workdir, anchor_options(), json.dumps(argument_attributes(ctx.spec.args))]
        try:
            run_tool(ctx, "triton-compile", cmd, env=toolchain.triton_env())
        except StageError as e:
            said = stop.recorded(ctx.workdir)
            if said is None:
                raise TritonPassFailed(e.stage, str(e), cmd=e.cmd, stderr=e.stderr) from e
            raise WorkerRefused(said[0], e.stage, said[1], cmd=e.cmd, stderr=e.stderr) from e
        _verify_layouts_carried(ctx.path(ARTIFACTS[5]))
        return ctx.path(ARTIFACTS[6])


def step(ctx):
    return Frontend().run(ctx)


def _verify_layouts_carried(path):
    from .. import toolchain
    from ...contract.stage_error import StageError
    from ...support.ir_utils import is_reshape_shape, is_type, name_of, op_of, walk
    toolchain.ensure_bindings()
    from mlir.ir import Context, Location, Module, RankedTensorType
    with open(path) as f:
        text = f.read()
    ctx = Context()
    ctx.allow_unregistered_dialects = True
    bare = []
    with ctx, Location.unknown():
        module = Module.parse(text)
        for raw in walk(module.operation):
            op = op_of(raw)
            values = list(op.results) + [a for r in raw.regions for b in r.blocks for a in b.arguments]
            for v in values:
                if not isinstance(v.type, RankedTensorType):
                    continue
                ty = RankedTensorType(v.type)
                elem = ty.element_type
                if (ty.rank == 0 or ty.encoding is not None or is_type(elem, "tt", "ptr")
                        or is_reshape_shape(v)):
                    continue
                bare.append("%s : %s" % (name_of(op), ty))
    if bare:
        raise StageError("triton-compile", "%s: %d tile(s) without a layout encoding, first %s"
                         % (os.path.basename(path), len(bare), "; ".join(bare[:3])),
                         artifact=path)


def emit_linalg(clean, workdir, lanes, anchor):
    """passes/1-frontend/02-ttclean.mlir through STEPS, each read from the one before and written to its artifact; `anchor`
    is anchor_options()."""
    from triton._C.libtriton import ir, passes

    ctx = ir.context()
    ir.load_dialects(ctx)
    src = clean
    for name, build, _ in STEPS:
        out = os.path.join(workdir, name)
        mod = ir.parse_mlir_module(src, ctx)
        pm = ir.pass_manager(ctx)
        build(pm, passes, lanes, anchor=anchor)
        passes.plugin.write_generic(pm, [out])
        pm.run(mod, out)
        src = out


def backend_available():
    """(ok, message) -- whether this interpreter's triton can target `cpu`."""
    try:
        import triton
    except Exception as e:  # noqa: BLE001
        return False, f"cannot import triton ({type(e).__name__}: {e})"
    have = sorted(triton.backends.backends)
    if "pytorchsim" not in have:
        return False, (f"triton {triton.__version__} at {triton.__file__} "
                       f"offers {have} -- no `pytorchsim`, so the frontend cannot target "
                       f"`cpu`. That backend is the pytorchsim extension's, linked into "
                       f"triton/backends/pytorchsim.")
    return True, f"triton {triton.__version__} ({', '.join(have)})"


def _main(argv):
    from pytorchsim_triton_compiler.contract import stop
    from pytorchsim_triton_compiler.contract.kernel_spec import load_spec

    if argv[1] == "--count-ops":
        from triton._C.libtriton import ir
        from triton.backends.compiler import GPUTarget
        from triton.compiler.compiler import make_backend
        ctx = ir.context()
        ir.load_dialects(ctx)
        make_backend(GPUTarget("cpu", 0, 0)).load_dialects(ctx)
        print(json.dumps({path: op_counts(path, ctx) for path in argv[2:]}))
        return

    kernel, lanes, workdir, anchor, stated = argv[1], int(argv[2]), argv[3], argv[4], json.loads(argv[5])
    ttir_path, clean_path = (os.path.join(workdir, a) for a in ARTIFACTS[:2])
    os.makedirs(os.path.join(workdir, PASS_DIR), exist_ok=True)

    print("[triton-compile] frontend", flush=True)
    module, ctx = emit_ttir(load_spec(kernel))
    annotate_arguments(module, ctx, stated)
    with open(ttir_path, "w") as f:
        f.write(str(module))
    try:
        refuse_atomics(module)
    except stop.Refusal as e:
        stop.record(workdir, e)
        raise

    n = drop_noops(module, ctx)
    if n:
        print(f"[triton-compile] {n} no-op(s) erased before the lowering", flush=True)
    reduce_tensor_asserts(module, ctx)
    with open(clean_path, "w") as f:
        f.write(str(module))

    print("[triton-compile] TTGIR and the lowering to linalg", flush=True)
    try:
        emit_linalg(clean_path, workdir, lanes, anchor)
    except RuntimeError:
        sys.exit(1)


if __name__ == "__main__":
    _main(sys.argv)
