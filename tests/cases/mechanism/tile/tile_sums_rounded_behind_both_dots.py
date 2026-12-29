"""Pins two dots in a row, each onto a decayed state, whose sums are rounded behind the second: each sum's loop runs at
the pops of its own dot. Breaks if the first dot's loop stays behind the second dot: its start is then a tile, and its
sums are stored in f32 for that loop to read (expect_ir)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N, M, K = 128, 128, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_sums_rounded_behind_both_dots(p_ptr, v_ptr, d_ptr, s_ptr, o_ptr, N: tl.constexpr, M: tl.constexpr,
                                           K: tl.constexpr):
        n, m, k = tl.arange(0, N), tl.arange(0, M), tl.arange(0, K)
        at = n[:, None] * M + m[None, :]
        p = tl.load(p_ptr + n[:, None] * K + k[None, :])
        v = tl.load(v_ptr + k[:, None] * M + m[None, :])
        w = tl.load(v_ptr + (K + k[:, None]) * M + m[None, :])
        d = tl.load(d_ptr + at)
        s, t = tl.load(s_ptr + at), tl.load(s_ptr + N * M + at)
        first = tl.dot(p, v, acc=s * d)
        second = tl.dot(p, w, acc=t * d)
        tl.store(o_ptr + at, first.to(tl.bfloat16))
        tl.store(o_ptr + N * M + at, second.to(tl.bfloat16))

    return tile_sums_rounded_behind_both_dots


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"p": torch.rand(N, K, generator=g).div(K).to(torch.bfloat16),
            "v": torch.randn(2, K, M, generator=g).to(torch.bfloat16),
            "d": torch.rand(N, M, generator=g), "s": torch.randn(2, N, M, generator=g)}


def reference(inputs):
    import torch
    return {"o": (inputs["s"] * inputs["d"] + inputs["p"].float() @ inputs["v"].float()).to(torch.bfloat16)}


SPEC = KernelSpec(
    name="tile_sums_rounded_behind_both_dots", kernel=kernel,
    signature={"p_ptr": "*bf16", "v_ptr": "*bf16", "d_ptr": "*fp32", "s_ptr": "*fp32", "o_ptr": "*bf16",
               "N": "constexpr", "M": "constexpr", "K": "constexpr"},
    constexprs={"N": N, "M": M, "K": K},
    args=[Arg("p", IN, "bfloat16", (N, K)), Arg("v", IN, "bfloat16", (2, K, M)), Arg("d", IN, "float32", (N, M)),
          Arg("s", IN, "float32", (2, N, M)), Arg("o", OUT, "bfloat16", (2, N, M))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-3,
    # NO LOOP STORES A TILE: what the two dots start from, their sums and the rounded sums are the pops'.
    expect_ir={"passes/3-target-specific/04-tpu-lower-dot.mlir": {"affine.vector_store": 0}},
)
