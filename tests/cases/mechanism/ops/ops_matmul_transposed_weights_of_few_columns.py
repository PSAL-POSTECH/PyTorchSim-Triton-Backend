"""x @ w.T, w a row an output feature and fewer of them than the lanes, over several pairs of K tiles. The matrix unit
takes w transposed; breaks where a later pair's weights are staged past the product's last column."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

M, K, N = 128, 1024, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_matmul_transposed_weights_of_few_columns(x_ptr, w_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr,
                                                     N: tl.constexpr):
        m, k, n = tl.arange(0, M), tl.arange(0, K), tl.arange(0, N)
        w = tl.trans(tl.load(w_ptr + n[:, None] * K + k[None, :]))
        tl.store(y_ptr + m[:, None] * N + n[None, :], tl.dot(tl.load(x_ptr + m[:, None] * K + k[None, :]), w))

    return ops_matmul_transposed_weights_of_few_columns


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M, K, generator=g).to(torch.bfloat16),
            "w": torch.randn(N, K, generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"y": inputs["x"].float().reshape(M, K) @ inputs["w"].float().reshape(N, K).t()}


SPEC = KernelSpec(
    name="ops_matmul_transposed_weights_of_few_columns", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*fp32", "M": "constexpr", "K": "constexpr",
               "N": "constexpr"},
    constexprs={"M": M, "K": K, "N": N},
    args=[Arg("x", IN, "bfloat16", (M, K)), Arg("w", IN, "bfloat16", (N, K)), Arg("y", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3)
