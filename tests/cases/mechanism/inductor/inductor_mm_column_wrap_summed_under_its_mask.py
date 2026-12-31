"""Inductor's mm template with one block over all of N, B in the scratchpad, and the sum of each row of the product:
`rn % N` repeats columns the store's mask and the sum's `tl.where` both drop, so the wrap is dropped. Breaks if the
select is not taken as a mask: B is then read by an index per element, which a scratchpad argument has no path for."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, N, K, BLOCK_N = 128, 448, 256, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mm_column_wrap_summed(A, B, C, S, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr):
        rm = tl.program_id(0) * M + tl.arange(0, M)
        rn = tl.arange(0, BLOCK_N)
        rk = tl.arange(0, K)
        a = tl.load(A + rm[:, None] * K + rk[None, :])
        b = tl.load(B + rk[:, None] * N + (rn % N)[None, :])
        c = tl.dot(a, b, out_dtype=tl.float32).to(tl.bfloat16)
        idx_m, idx_n = rm[:, None], rn[None, :]
        mask = (idx_m < M) & (idx_n < N)
        tl.store(C + (idx_m * N + idx_n), c, mask)
        tl.store(S + idx_m, tl.sum(tl.where(mask, c.to(tl.float32), 0.0), 1)[:, None], idx_m < M)

    return mm_column_wrap_summed


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(M, K, generator=g).to(torch.bfloat16),
            "b": torch.randn(K, N, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    c = (inputs["a"].float() @ inputs["b"].float()).to(torch.bfloat16)
    return {"c": c, "s": c.float().sum(1)}


SPEC = KernelSpec(
    name="mm_column_wrap_summed", kernel=kernel,
    signature={"A": "*bf16", "B": "*bf16", "C": "*bf16", "S": "*fp32", "M": "constexpr", "N": "constexpr",
               "K": "constexpr", "BLOCK_N": "constexpr"},
    constexprs={"M": M, "N": N, "K": K, "BLOCK_N": BLOCK_N},
    args=[Arg("a", IN, "bfloat16", (M, K)), Arg("b", IN, "bfloat16", (K, N), SCRATCHPAD),
          Arg("c", OUT, "bfloat16", (M, N)), Arg("s", OUT, "float32", (M,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-1,
)
