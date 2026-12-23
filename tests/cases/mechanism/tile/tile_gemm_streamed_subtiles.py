"""Pins a 512^3 dot of f32 loads cast to bf16 as one stream on the matrix unit, 2 N pairs x 2 K pairs of 128-lane tiles:
pops trail pushes by a whole panel of 64 inputs (tpuv6e: the queues hold them), C proven zero and
written at its first K pair. Breaks if the stream's depth changes, C is read, or values drift."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, K = 512, 512, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_streamed_subtiles(a_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
        m = tl.arange(0, M)
        n = tl.arange(0, N)
        k = tl.arange(0, K)
        a = tl.load(a_ptr + m[:, None] * K + k[None, :])
        b = tl.load(b_ptr + k[:, None] * N + n[None, :])
        tl.store(c_ptr + m[:, None] * N + n[None, :], tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16)))

    return tile_gemm_streamed_subtiles


def make_inputs(torch, seed=0):
    """The inputs rounded to bf16, the format the kernel casts the dots' operands to."""
    got = _f32_inputs(torch, seed)
    return {k: v.to(torch.bfloat16).to(v.dtype) if v.is_floating_point() else v for k, v in got.items()}


def _f32_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(M, K, generator=g), "b": torch.randn(K, N, generator=g)}


def reference(inputs):
    return {"c": inputs["a"] @ inputs["b"]}


# The dot's loops are unrolled (schedule_unit_instructions), so a count is what runs: C is 64 groups of 32 rows of
# 128 lanes, each popped once a K pair (two) and added at the second alone.
SPEC = KernelSpec(
    name="tile_gemm_streamed_subtiles", kernel=kernel,
    signature={"a_ptr": "*fp32", "b_ptr": "*fp32", "c_ptr": "*fp32",
               "M": "constexpr", "N": "constexpr", "K": "constexpr"},
    constexprs={"M": M, "N": N, "K": K},
    args=[Arg("a", IN, "float32", (M, K)), Arg("b", IN, "float32", (K, N)),
          Arg("c", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-2,
    expect_ir={"3-target-specific.mlir": {"arith.addf": 64, "togsim.wait": 4},
               "4-codegen.mlir": {"vcix.v.i": 128}},
    expect_ir_on={"tpuv3": {"3-target-specific.mlir": {"arith.addf": 34}, "4-codegen.mlir": {"vcix.v.i": 46}}},
)
