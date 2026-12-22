"""f32 narrowed to E4M3FN, the codes compared with torch's: both zeros, the subnormal steps and their ties, the
normal range's ties, 448 and the tie at 464, NaN of both signs, and random values within 464. Past 464 torch saturates
to 448 where the v6e and RISC-V give the NaN code, so no input goes there (a quantize clamps to 448 first); a NaN code
is compared as 0x7F (RISC-V's convert gives the positive one, torch and the v6e keep the sign). On tpuv6e (no
zvfofp8min in its isa) the narrowing is the v6e's integer arithmetic; a wrong rounding shows as a code one off."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N = 1024
EDGES = [0.0, -0.0, 2.0 ** -9, 2.0 ** -10, 3 * 2.0 ** -10, 1.5 * 2.0 ** -9, 2.0 ** -6, 2.0 ** -6 - 2.0 ** -10,
         1.0625, 1.1875, -1.0625, 448.0, -448.0, 456.0, 464.0, -464.0, 460.0, float("nan"), -float("nan"),
         2.0 ** -20, -2.0 ** -20, 0.0029296875, 0.0048828125]


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_fp8_e4m3_narrow_codes_kernel(x_ptr, o_ptr, N: tl.constexpr):
        i = tl.arange(0, N)
        c = tl.load(x_ptr + i).to(tl.float8e4nv).to(tl.uint8, bitcast=True).to(tl.int32)
        tl.store(o_ptr + i, tl.where((c & 0x7F) == 0x7F, 0x7F, c))

    return ops_fp8_e4m3_narrow_codes_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, generator=g, dtype=torch.float32) * torch.exp2(torch.randint(-12, 9, (N,), generator=g).float())
    x = x.clamp(-464.0, 464.0)
    x[:len(EDGES)] = torch.tensor(EDGES, dtype=torch.float32)
    return {"x": x}


def reference(inputs):
    import torch
    c = inputs["x"].to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int32)
    return {"o": torch.where((c & 0x7F) == 0x7F, torch.full_like(c, 0x7F), c)}


SPEC = KernelSpec(
    name="ops_fp8_e4m3_narrow_codes_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*i32", "N": "constexpr"},
    constexprs={"N": N},
    args=[Arg("x", IN, "float32", (N,)), Arg("o", OUT, "int32", (N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=0, atol=0,
    expect_ir_on={"tpuv6e": {"3-target-specific.mlir": {"vfncvt": 0}}},
)
