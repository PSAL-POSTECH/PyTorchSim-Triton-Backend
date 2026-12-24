"""C = A @ B + R with A held and B streamed by 128-column tiles in two buffers, each tile read while the one before is
multiplied: a tile's R, which its dot takes first, is loaded after the next tile's B in the source and starts before it
(place_waits)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, K, N, T = 192, 256, 768, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_read_ahead_matmul_residual_kernel(a_ptr, b_ptr, r_ptr, c_ptr, M: tl.constexpr, K: tl.constexpr,
                                              N: tl.constexpr, MP: tl.constexpr, T: tl.constexpr):
        rm, rk, rn = tl.arange(0, MP)[:, None], tl.arange(0, K), tl.arange(0, T)[None, :]
        a = tl.load(a_ptr + rm * K + rk[None, :], mask=rm < M, other=0.0)
        b0 = tl.load(b_ptr + rk[:, None] * N + rn)
        for t in range(0, N // T - 2, 2):
            b1 = tl.load(b_ptr + rk[:, None] * N + (t + 1) * T + rn)
            c = tl.dot(a, b0, out_dtype=tl.float32)
            r = tl.load(r_ptr + rm * N + t * T + rn, mask=rm < M, other=0.0)
            tl.store(c_ptr + rm * N + t * T + rn, (c + r).to(tl.bfloat16), mask=rm < M)
            b0 = tl.load(b_ptr + rk[:, None] * N + (t + 2) * T + rn)
            c = tl.dot(a, b1, out_dtype=tl.float32)
            r = tl.load(r_ptr + rm * N + (t + 1) * T + rn, mask=rm < M, other=0.0)
            tl.store(c_ptr + rm * N + (t + 1) * T + rn, (c + r).to(tl.bfloat16), mask=rm < M)
        b1 = tl.load(b_ptr + rk[:, None] * N + N - T + rn)
        c = tl.dot(a, b0, out_dtype=tl.float32)
        r = tl.load(r_ptr + rm * N + N - 2 * T + rn, mask=rm < M, other=0.0)
        tl.store(c_ptr + rm * N + N - 2 * T + rn, (c + r).to(tl.bfloat16), mask=rm < M)
        c = tl.dot(a, b1, out_dtype=tl.float32)
        r = tl.load(r_ptr + rm * N + N - T + rn, mask=rm < M, other=0.0)
        tl.store(c_ptr + rm * N + N - T + rn, (c + r).to(tl.bfloat16), mask=rm < M)

    return ops_read_ahead_matmul_residual_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(M, K, generator=g).to(torch.bfloat16),
            "b": torch.randn(K, N, generator=g).to(torch.bfloat16),
            "r": torch.randn(M, N, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    return {"c": (inputs["a"].float() @ inputs["b"].float() + inputs["r"].float()).to(torch.bfloat16)}


SPEC = KernelSpec(
    name="ops_read_ahead_matmul_residual_kernel",
    kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "r_ptr": "*bf16", "c_ptr": "*bf16", "M": "constexpr",
               "K": "constexpr", "N": "constexpr", "MP": "constexpr", "T": "constexpr"},
    constexprs={"M": M, "K": K, "N": N, "MP": 256, "T": T},
    args=[Arg("a", IN, "bfloat16", (M, K)), Arg("b", IN, "bfloat16", (K, N)),
          Arg("r", IN, "bfloat16", (M, N)), Arg("c", OUT, "bfloat16", (M, N))],
    grid=(1, 1, 1),
    reference=reference,
    make_inputs=make_inputs,
    rtol=2e-2, atol=2e-1,
)
