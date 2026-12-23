"""The misc unit's unpack_lo by its instruction through the generic call (sf.vc.v.iv 2, the field 8: the same form and
opcode as the SFU's vsin, the field tells them apart; a pure op), on an 8x128 tile of i32 words of two bf16 each,
lanes on axis 1, an i32 result: each lane's first 8 bf16 elements widened to f32, as bits. torch: the same
elements, shifted into the upper half."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N = 8, 128


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim

    @triton.jit
    def vcix_misc_unpack_lo_i32_kernel(x_ptr, u_ptr, M: tl.constexpr, N: tl.constexpr):
        offs = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
        x = tl.load(x_ptr + offs)
        u = pytorchsim.vcix("v.iv", opcode=2, imm=8, args=[x], layout=pytorchsim.lane_layout(1),
                            out=(M, N), dtype=tl.int32)
        tl.store(u_ptr + offs, u)

    return vcix_misc_unpack_lo_i32_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = (torch.randn(2 * M, N, generator=g, dtype=torch.float32)).to(torch.bfloat16).view(torch.int16)
    h = h.to(torch.int32) & 0xFFFF
    lo, hi = h[0::2], h[1::2]
    return {"x": (lo | (hi << 16)).to(torch.int32)}


def _elements(x):
    import torch
    w = x.to(torch.int64) & 0xFFFFFFFF
    halves = torch.stack([w & 0xFFFF, (w >> 16) & 0xFFFF], dim=1).reshape(2 * M, N)  # element e = word e//2, half e%2
    return (halves << 16).to(torch.int32).view(torch.float32)


def reference(inputs):
    import torch
    u = _elements(inputs["x"])[0:0 + M].contiguous()
    return {"u": u.view(torch.int32)}


SPEC = KernelSpec(
    name="vcix_misc_unpack_lo_i32_kernel", kernel=kernel,
    signature={"x_ptr": "*i32", "u_ptr": "*i32", "M": "constexpr", "N": "constexpr"},
    constexprs={"M": M, "N": N},
    args=[Arg("x", IN, "int32", (M, N)), Arg("u", OUT, "int32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-4, atol=1e-5,
)
