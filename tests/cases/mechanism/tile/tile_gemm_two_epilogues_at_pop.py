"""Pins a 512^3 bf16 dot whose f32 result is rounded to bf16 and stored, and whose rounded value is squared and stored
too: both run on the pops of each N pair's last K pair, the value rounded once.
Breaks if either stays a loop after the dot, which stores the f32 result and loads it back (expect_ir)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, K = 512, 512, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_two_epilogues_at_pop(a_ptr, b_ptr, c_ptr, d_ptr, M: tl.constexpr, N: tl.constexpr,
                                       K: tl.constexpr):
        m = tl.arange(0, M)
        n = tl.arange(0, N)
        k = tl.arange(0, K)
        a = tl.load(a_ptr + m[:, None] * K + k[None, :])
        b = tl.load(b_ptr + k[:, None] * N + n[None, :])
        acc = tl.dot(a, b, out_dtype=tl.float32)
        out = acc.to(tl.bfloat16)
        tl.store(c_ptr + m[:, None] * N + n[None, :], out)
        wide = out.to(tl.float32)
        tl.store(d_ptr + m[:, None] * N + n[None, :], wide * wide)

    return tile_gemm_two_epilogues_at_pop


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(M, K, generator=g).to(torch.bfloat16),
            "b": torch.randn(K, N, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    acc = inputs["a"].float() @ inputs["b"].float()
    return {"c": acc.to(torch.bfloat16), "d": acc.to(torch.bfloat16).float() ** 2}


SPEC = KernelSpec(
    name="tile_gemm_two_epilogues_at_pop", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*bf16", "d_ptr": "*fp32",
               "M": "constexpr", "N": "constexpr", "K": "constexpr"},
    constexprs={"M": M, "N": N, "K": K},
    args=[Arg("a", IN, "bfloat16", (M, K)), Arg("b", IN, "bfloat16", (K, N)),
          Arg("c", OUT, "bfloat16", (M, N)), Arg("d", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=4e-2, atol=4e-2,
    expect_ir={"3-target-specific.mlir": {"arith.truncf": 0, "affine.vector_load": 0}},
)
