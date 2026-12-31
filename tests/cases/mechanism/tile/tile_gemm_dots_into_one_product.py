"""x0 @ w0 + x1 @ w1 + x2 @ w2 in bf16, a K tile of 128 each, every tile loaded ahead of the dots, as a convolution's
taps are. Breaks if the one stream the three dots are takes a K tile, or its weights, from another dot's operands."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

M, K, N = 512, 128, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_dots_into_one_product(x_ptr, w_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
        m, k, n = tl.arange(0, M), tl.arange(0, K), tl.arange(0, N)
        x0, x1, x2 = [tl.load(x_ptr + (i * M + m[:, None]) * K + k[None, :]) for i in (0, 1, 2)]
        w0, w1, w2 = [tl.load(w_ptr + (i * K + k[:, None]) * N + n[None, :]) for i in (0, 1, 2)]
        tl.store(y_ptr + m[:, None] * N + n[None, :], tl.dot(x2, w2, tl.dot(x1, w1, tl.dot(x0, w0))))

    return tile_gemm_dots_into_one_product


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(3 * M, K, generator=g).to(torch.bfloat16),
            "w": torch.randn(3 * K, N, generator=g).to(torch.bfloat16)}


def reference(inputs):
    x, w = inputs["x"].float().reshape(3, M, K), inputs["w"].float().reshape(3, K, N)
    return {"y": (x @ w).sum(0)}


SPEC = KernelSpec(
    name="tile_gemm_dots_into_one_product", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*fp32", "M": "constexpr", "K": "constexpr",
               "N": "constexpr"},
    constexprs={"M": M, "K": K, "N": N},
    args=[Arg("x", IN, "bfloat16", (3 * M, K)), Arg("w", IN, "bfloat16", (3 * K, N)), Arg("y", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3)
