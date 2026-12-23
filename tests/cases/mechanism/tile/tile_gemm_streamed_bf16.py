"""Pins a bf16 512^3 dot accumulated in f32 on the matrix unit: A and B go as words of two bf16 and
every vmatprep, vmatpush and vmatmul says format 3, both halves of the depth pushed as bf16 (imm 11
and -13). Breaks if a format says f32 or f16 (the bits read wrong) or the stream changes shape."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, K = 512, 512, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_streamed_bf16(a_ptr, b_ptr, c_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
        m = tl.arange(0, M)
        n = tl.arange(0, N)
        k = tl.arange(0, K)
        a = tl.load(a_ptr + m[:, None] * K + k[None, :])
        b = tl.load(b_ptr + k[:, None] * N + n[None, :])
        tl.store(c_ptr + m[:, None] * N + n[None, :], tl.dot(a, b))

    return tile_gemm_streamed_bf16


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(M, K, generator=g).to(torch.bfloat16),
            "b": torch.randn(K, N, generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"c": inputs["a"].float() @ inputs["b"].float()}


# The dot's loops are unrolled (schedule_unit_instructions), so a count is what runs: C is 64 groups of 32 rows of
# 128 lanes, each popped once a K pair (two); four panels (two N pairs, two K pairs) of two pushes a half of the
# depth, a vmatprep a push.
SPEC = KernelSpec(
    name="tile_gemm_streamed_bf16", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*fp32",
               "M": "constexpr", "N": "constexpr", "K": "constexpr"},
    constexprs={"M": M, "N": N, "K": K},
    args=[Arg("a", IN, "bfloat16", (M, K)), Arg("b", IN, "bfloat16", (K, N)),
          Arg("c", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
    expect_ir={"3-target-specific.mlir": {"togsim.wait": 4},
               "4-codegen.mlir": {"vcix.v.i": 128, "imm = 11 : i64, opcode = 1": 8,
                                   "imm = -13 : i64, opcode = 1": 8, "imm = 3 : i64, opcode = 2": 16}},
    expect_ir_on={"tpuv3": {"4-codegen.mlir": {"vcix.v.i": 122, "imm = 11 : i64, opcode = 1": 38,
                                                "imm = -13 : i64, opcode = 1": 0,
                                                "imm = 3 : i64, opcode = 2": 0}}},
)
