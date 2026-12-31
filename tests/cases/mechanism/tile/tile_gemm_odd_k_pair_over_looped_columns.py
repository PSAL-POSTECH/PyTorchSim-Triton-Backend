"""A dot of three K pairs over eight N pairs: tile_gemm_odd_k_pair_over_columns with the N pairs in a loop. Breaks if a
sum's columns are reckoned from those of the K pair being pushed and not from the loop's."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, K, BK = 1024, 2048, 768, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_odd_k_pair_over_looped_columns(a_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                                             BK: tl.constexpr):
        m, n, k = tl.arange(0, M), tl.arange(0, N), tl.arange(0, BK)
        a = tl.load(a_ptr + m[:, None] * K + k[None, :], mask=(k < K)[None, :], other=0.0)
        b = tl.load(b_ptr + k[:, None] * N + n[None, :], mask=(k < K)[:, None], other=0.0)
        tl.store(c_ptr + m[:, None] * N + n[None, :], tl.dot(a, b))

    return tile_gemm_odd_k_pair_over_looped_columns


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(M, K, generator=g).bfloat16(), "b": torch.randn(K, N, generator=g).bfloat16()}


def reference(inputs):
    return {"c": inputs["a"].float() @ inputs["b"].float()}


SPEC = KernelSpec(
    name="tile_gemm_odd_k_pair_over_looped_columns", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*fp32",
               "M": "constexpr", "N": "constexpr", "K": "constexpr", "BK": "constexpr"},
    constexprs={"M": M, "N": N, "K": K, "BK": BK},
    args=[Arg("a", IN, "bfloat16", (M, K)), Arg("b", IN, "bfloat16", (K, N)), Arg("c", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
)
