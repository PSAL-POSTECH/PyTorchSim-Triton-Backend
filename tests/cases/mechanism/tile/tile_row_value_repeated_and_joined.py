"""Pins a softmax block that keeps a row's maximum as L equal values and repeats them for its keys, as vLLM's
broadcast_minor does: the scores, a stored tile, are read as [rows, keys / L, L], and their exponentials are summed
along the row and stored as bf16 in one loop.
Breaks if the repeated maximum is stored for the scores' loop to read (expect_ir) or its copies meet other keys."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, K, L = 256, 512, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_row_value_repeated_and_joined(s_ptr, m_ptr, p_ptr, l_ptr, M: tl.constexpr, K: tl.constexpr,
                                           L: tl.constexpr):
        r, k, e = tl.arange(0, M), tl.arange(0, K), tl.arange(0, L)
        s = tl.load(s_ptr + r[:, None] * K + k[None, :])
        m = tl.load(m_ptr + r[:, None] * L + e[None, :])
        p = tl.exp(s - tl.reshape(tl.broadcast_to(m[:, None, :], (M, K // L, L)), (M, K)))
        l = tl.sum(p, axis=1)
        tl.store(p_ptr + r[:, None] * K + k[None, :], p.to(tl.bfloat16))
        tl.store(l_ptr + r, l)

    return tile_row_value_repeated_and_joined


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"s": torch.randn(M, K, generator=g), "m": torch.randn(M, L, generator=g)}


def reference(inputs):
    import torch
    p = torch.exp(inputs["s"] - inputs["m"].repeat(1, K // L))
    return {"p": p.to(torch.bfloat16), "l": p.sum(1)}


SPEC = KernelSpec(
    name="tile_row_value_repeated_and_joined", kernel=kernel,
    signature={"s_ptr": "*fp32", "m_ptr": "*fp32", "p_ptr": "*bf16", "l_ptr": "*fp32",
               "M": "constexpr", "K": "constexpr", "L": "constexpr"},
    constexprs={"M": M, "K": K, "L": L},
    args=[Arg("s", IN, "float32", (M, K)), Arg("m", IN, "float32", (M, L)),
          Arg("p", OUT, "bfloat16", (M, K)), Arg("l", OUT, "float32", (M,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-2, atol=1e-2,
    # ONE LOOP IS THE CLAIM: s and m are read, p (bf16) and the row sum are written, and no f32 tile between.
    expect_ir={"2-target-independent.mlir": {"affine.vector_load": 2, "affine.vector_store": 2, "vector.reduction": 1}},
)
