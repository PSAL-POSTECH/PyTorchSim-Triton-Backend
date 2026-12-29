"""Gemma's position times frequency, an outer product in an f32 dot with one live K row.

The eight-row tile is padded as it enters the matrix unit. Reading 128 f32 elements
before rounding them to bf16 would take LMUL 16 on v6e. The result includes the
last position and frequency so a dropped half or a nonzero padded row is visible.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import Arg, IN, KernelSpec, OUT

M, N, K = 128, 128, 8


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_dot_f32_outer_product_kernel(freq, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
        m, n, k = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
        a = tl.load(freq + m[:, None] + k[None, :], k[None, :] < 1, other=0.0).to(tl.float32)
        positions = (k[:, None] * N + n[None, :]).to(tl.float32)
        b = tl.where(k[:, None] < 1, positions, 0.0)
        tl.store(out + m[:, None] * N + n[None, :], tl.dot(a, b))

    return ops_dot_f32_outer_product_kernel


def make_inputs(torch, seed=0):
    return {"freq": torch.randn(M, generator=torch.Generator().manual_seed(seed)).bfloat16()}


def reference(inputs):
    import torch
    return {"out": inputs["freq"].float()[:, None] * torch.arange(N)[None, :]}


SPEC = KernelSpec(
    name="ops_dot_f32_outer_product_kernel", kernel=kernel,
    signature={"freq": "*bf16", "out": "*fp32", "M": "constexpr", "N": "constexpr", "K": "constexpr"},
    constexprs={"M": M, "N": N, "K": K},
    args=[Arg("freq", IN, "bfloat16", (M,)), Arg("out", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
