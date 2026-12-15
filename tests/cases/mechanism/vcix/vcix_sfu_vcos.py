"""The SFU's vcos by its instruction through the generic call (sf.vc.v.iv 2, the field 1: the same form and opcode as
vsin, the field tells them apart), an 8x128 f32 tile, lanes on axis 1. torch: cos."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N = 8, 128


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim

    @triton.jit
    def vcix_sfu_vcos_kernel(x_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr):
        offs = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
        x = tl.load(x_ptr + offs)
        y = pytorchsim.vcix("v.iv", opcode=2, imm=1, args=[x], layout=pytorchsim.lane_layout(1))
        tl.store(o_ptr + offs, y)

    return vcix_sfu_vcos_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M, N, generator=g, dtype=torch.float32)}


def reference(inputs):
    import torch
    return {"o": torch.cos(inputs["x"])}


SPEC = KernelSpec(
    name="vcix_sfu_vcos_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "M": "constexpr", "N": "constexpr"},
    constexprs={"M": M, "N": N},
    args=[Arg("x", IN, "float32", (M, N)), Arg("o", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-4, atol=1e-5,
)
