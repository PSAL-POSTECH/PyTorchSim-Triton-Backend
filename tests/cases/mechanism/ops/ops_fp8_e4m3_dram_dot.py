"""E4M3FN operands from DRAM, a dot accumulated in f32, as a quantized linear multiplies them. On tpuv6e
(tpu_vpu_fp8_b11) A is widened to bf16 by the vector unit (misc.unpack_b11 and its corrections) and B pushed as E4M3
under it; elsewhere both go as words of four E4M3 rows (format 2). The dot
names no max_num_imprecise_acc, as Inductor's templates do not: the backend's default (0) is taken."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, K = 128, 256, 512
BM, BN, BK = 128, 128, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_fp8_e4m3_dram_dot_kernel(a_ptr, b_ptr, c_ptr,
                                     M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        offs_m = tl.program_id(0) * BM + tl.arange(0, BM)
        offs_n = tl.program_id(1) * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            a = tl.load(a_ptr + offs_m[:, None] * K + (k + offs_k)[None, :])
            b = tl.load(b_ptr + (k + offs_k)[:, None] * N + offs_n[None, :])
            acc += tl.dot(a, b, out_dtype=tl.float32)
        tl.store(c_ptr + offs_m[:, None] * N + offs_n[None, :], acc)

    return ops_fp8_e4m3_dram_dot_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    d = torch.float8_e4m3fn
    return {"a": (torch.randn(M, K, generator=g) * 4).to(d), "b": (torch.randn(K, N, generator=g) * 4).to(d)}


def reference(inputs):
    import torch
    return {"c": torch.matmul(inputs["a"].double(), inputs["b"].double()).float()}


#: A vmatmul (vcix.iv opcode 0) of an E4M3 A: format 2, with or without the latch (4) and the lower half alone (8).
E4M3_MATMUL = tuple(f"imm = {2 | latch | lower} : i64, opcode = 0" for latch in (0, 4) for lower in (0, 8))

SPEC = KernelSpec(
    name="ops_fp8_e4m3_dram_dot_kernel",
    kernel=kernel,
    signature={"a_ptr": "*fp8e4nv", "b_ptr": "*fp8e4nv", "c_ptr": "*fp32",
               "M": "constexpr", "N": "constexpr", "K": "constexpr",
               "BM": "constexpr", "BN": "constexpr", "BK": "constexpr"},
    constexprs={"M": M, "N": N, "K": K, "BM": BM, "BN": BN, "BK": BK},
    args=[Arg("a", IN, "float8_e4m3fn", (M, K)), Arg("b", IN, "float8_e4m3fn", (K, N)),
          Arg("c", OUT, "float32", (M, N))],
    grid=(M // BM, N // BN),
    reference=reference,
    make_inputs=make_inputs,
    rtol=1e-5, atol=1e-4,
    expect_ir_on={"tpuv6e": {"09-custom.mlir": {E4M3_MATMUL: 0}},
                  "tpuv3": {"09-custom.mlir": {"imm = 10 : i32, opcode = 2": 0}}},
)
