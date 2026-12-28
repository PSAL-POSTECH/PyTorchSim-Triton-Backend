"""Every bf16 code widened to f32, and f32 words of every upper half, each with six lower halves, rounded to bf16: the
bits are torch's, the sign of a zero and every subnormal too, and a NaN stays one. Breaks if the Misc unit's unpack or
pack is given another half or length than its value's, or if the core makes a conversion (expect_ir)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N = 1 << 16
LOWER = (0x0000, 0x0001, 0x7FFF, 0x8000, 0x8001, 0xFFFF)      # a bf16's own value, a tie, and what lies beside them


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_bf16_every_code_kernel(x_ptr, wide_ptr, y_ptr, narrow_ptr, N: tl.constexpr):
        i = tl.program_id(0) * N + tl.arange(0, N)
        wide = tl.load(x_ptr + i).to(tl.float32)
        tl.store(wide_ptr + i, tl.where(wide != wide, 0, wide.to(tl.int32, bitcast=True)))
        narrow = tl.load(y_ptr + i).to(tl.bfloat16).to(tl.int16, bitcast=True)
        tl.store(narrow_ptr + i, tl.where((narrow & 0x7FFF) > 0x7F80, 0, narrow))

    return ops_bf16_every_code_kernel


def make_inputs(torch, seed=0):
    codes = torch.arange(-N // 2, N // 2, dtype=torch.int32)
    return {"x": codes.to(torch.int16).repeat(len(LOWER)).view(torch.bfloat16),
            "y": torch.cat([codes << 16 | low for low in LOWER]).view(torch.float32)}


def reference(inputs):
    import torch
    wide, narrow = inputs["x"].to(torch.float32), inputs["y"].to(torch.bfloat16)
    return {"wide": torch.where(wide.isnan(), 0, wide.view(torch.int32)),
            "narrow": torch.where(narrow.isnan(), 0, narrow.view(torch.int16))}


SIZE = (N * len(LOWER),)
BY_THE_UNIT = {"3-target-specific.mlir": {"arith.extf": 0, "arith.truncf": 0}}
SPEC = KernelSpec(
    name="ops_bf16_every_code_kernel", kernel=kernel,
    signature={"x_ptr": "*bf16", "wide_ptr": "*i32", "y_ptr": "*fp32", "narrow_ptr": "*i16", "N": "constexpr"},
    constexprs={"N": N},
    args=[Arg("x", IN, "bfloat16", SIZE), Arg("wide", OUT, "int32", SIZE),
          Arg("y", IN, "float32", SIZE), Arg("narrow", OUT, "int16", SIZE)],
    grid=(len(LOWER),), reference=reference, make_inputs=make_inputs,
    rtol=0, atol=0,
    expect_ir_on={"tpuv6e": BY_THE_UNIT, "tpuv3": BY_THE_UNIT},
)
