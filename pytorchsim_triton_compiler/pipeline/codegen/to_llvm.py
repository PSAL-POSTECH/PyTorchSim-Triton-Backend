"""convert-to-llvm, the one conversion to the LLVM dialect both codegens run: the registered MLIR passes in STEPS (a second
lower-affine after the strided metadata is expanded), after the retyped bank views as casts and, for the timed binary,
the asserts erased; a pytorchsim op left past them is refused. What is the machine's own (the scratchpad's reservation)
is the codegen's."""
from ...support.passes import forbidden_ops, pass_name

NAME = pass_name(__name__)

STEPS = [
    "convert-linalg-to-loops",
    "convert-vector-to-scf{full-unroll=true}",
    "lower-affine",
    "expand-strided-metadata",
    "lower-affine",
    "finalize-memref-to-llvm",
    "func.func(lower-vector-multi-reduction)",
    "convert-vector-to-llvm",
    "convert-arith-to-llvm",
    "convert-math-to-llvm",
    "convert-math-to-libm",
    "convert-vector-to-llvm",
    "convert-scf-to-cf",
    "convert-cf-to-llvm",
    "convert-func-to-llvm",
    "convert-arith-to-llvm",
    "convert-index-to-llvm",
    "convert-ub-to-llvm",
    "reconcile-unrealized-casts",
]

PIPELINE = "builtin.module(" + ",".join(STEPS) + ")"


def _remove_asserts(module):
    """Every cf.assert out of the timed binary: gem5 runs it over data no one reads, where an index or a value
    check of the real data would fail and end the run before its last dump."""
    from ...dialect.pytorchsim import ops_named
    for op in ops_named(module, "cf.assert"):
        op.erase()


def run(module, *, timing=False, dump=None, lap=None, **_):
    """Lower `module` to the LLVM dialect in place, refused when a pytorchsim op is left (the target lowers every
    one, and the togsim records are none); `dump(name, module)`, when given, runs after each step. No scratchpad is
    reserved here: no reservations are returned."""
    from mlir.passmanager import PassManager
    from ...support.bank_layout import lower_retyped_views
    ctx = module.context
    if timing:
        _remove_asserts(module)
    lower_retyped_views(module)
    left = forbidden_ops(("pytorchsim.*",), module)
    if left:
        raise RuntimeError(f"{NAME}: the target left {', '.join(f'{n} x{c}' for n, c, _ in left)}, which the "
                           f"codegen does not lower. First one: {left[0][2]}")
    if lap is not None:
        lap(f"{NAME}: its own steps")


    def run_steps(pipeline):
        passes = PassManager.parse(pipeline, ctx)
        passes.enable_verifier(False)       # once, after the last step
        passes.run(module.operation)
    if dump is None:
        run_steps(PIPELINE)
    else:
        for step in STEPS:
            run_steps(f"builtin.module({step})")
            dump(step.split("{")[0].split("(")[-1].rstrip(")"), module)
    module.operation.verify()
    return []
