"""Pins a 128 x 16 x 1024 bf16 dot whose columns are folded by max, one f32 a column: on tpuv3 its N tiles are one loop, and the
walk over C's columns runs at the pops, a trip storing the maxima of the tiles it finishes. Breaks if a row of the walk is an index
the store's affine map does not take (code generation stops), or another trip's (values)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, K = 128, 1024, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_column_max_in_a_tile_loop(a_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
        m = tl.arange(0, M)
        n = tl.arange(0, N)
        k = tl.arange(0, K)
        a = tl.load(a_ptr + m[:, None] * K + k[None, :])
        b = tl.load(b_ptr + k[:, None] * N + n[None, :])
        acc = tl.dot(a, b, out_dtype=tl.float32)
        tl.store(c_ptr + n, tl.max(acc, 0))

    return tile_gemm_column_max_in_a_tile_loop


def make_inputs(torch, seed=0):
    # Small integers: every sum is exact in f32.
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randint(-4, 5, (M, K), generator=g).to(torch.bfloat16),
            "b": torch.randint(-4, 5, (K, N), generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"c": (inputs["a"].float() @ inputs["b"].float()).amax(0)}


SPEC = KernelSpec(
    name="tile_gemm_column_max_in_a_tile_loop", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*fp32", "M": "constexpr", "N": "constexpr", "K": "constexpr"},
    constexprs={"M": M, "N": N, "K": K},
    args=[Arg("a", IN, "bfloat16", (M, K)), Arg("b", IN, "bfloat16", (K, N)), Arg("c", OUT, "float32", (N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
