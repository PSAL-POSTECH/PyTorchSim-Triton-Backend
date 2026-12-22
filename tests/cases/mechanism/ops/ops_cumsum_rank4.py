"""`tl.cumsum(x, axis=3)` on a RANK-4 tile -- an add scan that ttx.cumsum cannot hold.

WHAT IT PINS. CumSumConverter turns an add scan into ttx.cumsum only for rank 1 or 2
with axis == rank-1, the shapes ttx.cumsum's verifier (CumSum.cpp:63-70) accepts. Its
guard used to read `rank != 1 && rank != 2 && axis != rank - 1`, so a rank-4 scan on
its last axis passed it and was converted, and the verifier then rejected the module:
the in-chunk g.cumsum of Qwen3-Next's gated DeltaNet prefill (tensor<16x16x2x64xf32>,
axis 3) failed that way. The guard is now `(rank != 1 && rank != 2) || axis != rank - 1`,
so this scan stays a tt.scan and pipeline/target_independent/expand_unsupported_ops.py
expands it, as it does any rank and axis (ops_scan_outer_axis.py).

A rank-4 last-axis tl.cumsum must stay a tt.scan and be expanded, not become a ttx.cumsum. POSITIVE.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

A, B, C, N = 2, 4, 2, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_cumsum_rank4_kernel(x_ptr, o_ptr, A: tl.constexpr, B: tl.constexpr,
                                C: tl.constexpr, N: tl.constexpr):
        ra = tl.arange(0, A)[:, None, None, None]
        rb = tl.arange(0, B)[None, :, None, None]
        rc = tl.arange(0, C)[None, None, :, None]
        rn = tl.arange(0, N)[None, None, None, :]
        idx = ((ra * B + rb) * C + rc) * N + rn
        x = tl.load(x_ptr + idx)
        tl.store(o_ptr + idx, tl.cumsum(x, axis=3))

    return ops_cumsum_rank4_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(A, B, C, N, generator=g, dtype=torch.float32)}


def reference(inputs):
    return {"o": inputs["x"].cumsum(dim=3)}


SPEC = KernelSpec(
    name="ops_cumsum_rank4_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "A": "constexpr",
               "B": "constexpr", "C": "constexpr", "N": "constexpr"},
    constexprs={"A": A, "B": B, "C": C, "N": N},
    args=[Arg("x", IN, "float32", (A, B, C, N)), Arg("o", OUT, "float32", (A, B, C, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
