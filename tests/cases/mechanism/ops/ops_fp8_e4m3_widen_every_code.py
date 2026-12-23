"""Every E4M3FN code widened to f32, bit-exact with torch, the sign of each non-NaN result too. On tpuv6e (no
zvfofp8min in its isa) the widening is the v6e's: misc.unpack_b11 of the bits, times 16, selects for -0 (0x80, a NaN
read as B11) and NaN (0x7F, 0xFF, 30 read as B11); a wrong select shows as a sign or NaN mismatch."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N = 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_fp8_e4m3_widen_every_code_kernel(x_ptr, o_ptr, s_ptr, N: tl.constexpr):
        i = tl.arange(0, N)
        v = tl.load(x_ptr + i).to(tl.float32)
        tl.store(o_ptr + i, v)
        bits = v.to(tl.int32, bitcast=True)
        tl.store(s_ptr + i, tl.where(v != v, 0, (bits >> 31) & 1))

    return ops_fp8_e4m3_widen_every_code_kernel


def make_inputs(torch, seed=0):
    codes = torch.arange(N, dtype=torch.int32).remainder(256).to(torch.uint8)
    return {"x": codes.view(torch.float8_e4m3fn)}


def reference(inputs):
    import torch
    v = inputs["x"].to(torch.float32)
    sign = (v.view(torch.int32) >> 31) & 1
    return {"o": v, "s": torch.where(torch.isnan(v), torch.zeros_like(sign), sign)}


SPEC = KernelSpec(
    name="ops_fp8_e4m3_widen_every_code_kernel", kernel=kernel,
    signature={"x_ptr": "*fp8e4nv", "o_ptr": "*fp32", "s_ptr": "*i32", "N": "constexpr"},
    constexprs={"N": N},
    args=[Arg("x", IN, "float8_e4m3fn", (N,)), Arg("o", OUT, "float32", (N,)), Arg("s", OUT, "int32", (N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=0, atol=0,
    expect_ir_on={"tpuv6e": {"3-target-specific.mlir": {"vfwcvt": 0}}},
)
