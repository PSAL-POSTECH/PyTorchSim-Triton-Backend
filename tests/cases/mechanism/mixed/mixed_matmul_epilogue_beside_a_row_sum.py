"""A matmul's result goes through an elementwise op as the matrix unit pops it, and each of its rows is summed as well:
the pops store the plain result too, for the sum. Breaks it: the sum not taken for a reader of that buffer."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, K = 64, 128, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mixed_matmul_epilogue_beside_a_row_sum_kernel(a_ptr, b_ptr, o_ptr, s_ptr, M: tl.constexpr, N: tl.constexpr,
                                                      K: tl.constexpr):
        m, n, k = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
        a = tl.load(a_ptr + m[:, None] * K + k[None, :])
        b = tl.load(b_ptr + k[:, None] * N + n[None, :])
        product = tl.dot(a, b, out_dtype=tl.float32)
        tl.store(o_ptr + m[:, None] * N + n[None, :], tl.maximum(product, 0.0))
        tl.store(s_ptr + m, tl.sum(product, axis=1))

    return mixed_matmul_epilogue_beside_a_row_sum_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randint(-4, 5, (M * K,), generator=g).to(torch.bfloat16),
            "b": torch.randint(-4, 5, (K * N,), generator=g).to(torch.bfloat16)}


def reference(inputs):
    product = inputs["a"].float().reshape(M, K) @ inputs["b"].float().reshape(K, N)
    return {"o": product.clamp(min=0).reshape(-1), "s": product.sum(1)}


SPEC = KernelSpec(
    name="mixed_matmul_epilogue_beside_a_row_sum_kernel", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "o_ptr": "*fp32", "s_ptr": "*fp32", "M": "constexpr",
               "N": "constexpr", "K": "constexpr"},
    constexprs={"M": M, "N": N, "K": K},
    args=[Arg("a", IN, "bfloat16", (M * K,)), Arg("b", IN, "bfloat16", (K * N,)),
          Arg("o", OUT, "float32", (M * N,)), Arg("s", OUT, "float32", (M,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
