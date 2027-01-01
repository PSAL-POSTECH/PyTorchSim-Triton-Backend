"""x @ w for x's 256 rows in two tiles of 128, cast to bf16; every tensor in the scratchpad (Arg.memory). K and N are
two lane rounds, so a tile's second one starts 256 rows behind its first, not 128. Breaks if a tile of x is copied
before the matrix unit reads it, or the product before it is stored."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, K, N, B = 256, 256, 256, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_scratchpad_rows_in_tiles(x_ptr, w_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                                           B: tl.constexpr):
        k, n = tl.arange(0, K), tl.arange(0, N)
        w = tl.load(w_ptr + k[:, None] * N + n[None, :])
        for first in tl.static_range(0, M, B):
            m = first + tl.arange(0, B)
            acc = tl.dot(tl.load(x_ptr + m[:, None] * K + k[None, :]), w)
            tl.store(y_ptr + m[:, None] * N + n[None, :], acc.to(tl.bfloat16))

    return tile_gemm_scratchpad_rows_in_tiles


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M, K, generator=g).to(torch.bfloat16),
            "w": torch.randn(K, N, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    return {"y": (inputs["x"].reshape(M, K).float() @ inputs["w"].reshape(K, N).float()).to(torch.bfloat16)}


SPEC = KernelSpec(
    name="tile_gemm_scratchpad_rows_in_tiles", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*bf16", "M": "constexpr", "K": "constexpr",
               "N": "constexpr", "B": "constexpr"},
    constexprs={"M": M, "K": K, "N": N, "B": B},
    args=[Arg("x", IN, "bfloat16", (M, K), SCRATCHPAD), Arg("w", IN, "bfloat16", (K, N), SCRATCHPAD),
          Arg("y", OUT, "bfloat16", (M, N), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-2,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.fused_dot": 2, "affine.vector_load": 0}},
)
