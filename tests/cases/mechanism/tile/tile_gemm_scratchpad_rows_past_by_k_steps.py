"""x @ w' in two steps of K, w' of 100 rows on a tile of 128 with w in the scratchpad (Arg.memory): no op reads the
other 28 rows. In the last step they lie past the slot. Breaks if the bound that leaves them out is dropped because the
first step's tile lies in it: the kernel is refused."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, N, K, BN, BK = 8, 100, 256, 128, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_scratchpad_rows_past_by_k_steps(x_ptr, w_ptr, y_ptr, M: tl.constexpr, N: tl.constexpr,
                                                  K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        m, n = tl.arange(0, M)[:, None], tl.arange(0, BN)[None, :]
        acc = tl.zeros((M, BN), dtype=tl.float32)
        for step in range(0, tl.cdiv(K, BK)):
            k = step * BK + tl.arange(0, BK)
            x = tl.load(x_ptr + m * K + k[None, :])
            acc = tl.dot(x, tl.load(w_ptr + n * K + k[:, None], mask=n < N, other=0.0), acc)
        tl.store(y_ptr + m * N + n, acc.to(tl.bfloat16), mask=n < N)

    return tile_gemm_scratchpad_rows_past_by_k_steps


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M, K, generator=g).to(torch.bfloat16),
            "w": torch.randn(N, K, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    return {"y": (inputs["x"].reshape(M, K).float() @ inputs["w"].reshape(N, K).float().T).to(torch.bfloat16)}


SPEC = KernelSpec(
    name="tile_gemm_scratchpad_rows_past_by_k_steps", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*bf16", "M": "constexpr", "N": "constexpr",
               "K": "constexpr", "BN": "constexpr", "BK": "constexpr"},
    constexprs={"M": M, "N": N, "K": K, "BN": BN, "BK": BK},
    args=[Arg("x", IN, "bfloat16", (M, K), SCRATCHPAD), Arg("w", IN, "bfloat16", (N, K), SCRATCHPAD),
          Arg("y", OUT, "bfloat16", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-2,
)
