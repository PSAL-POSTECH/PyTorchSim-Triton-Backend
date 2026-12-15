"""Two special functions in a loop of T tiles through the generic call, vexp (sf.vc.v.iv 3) then vsin (sf.vc.v.iv 2,
field 0) on each 8x128 f32 tile: sync ops of one unit, the second reading the first's result. torch: sin(exp(x))."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, T = 8, 128, 4


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim

    @triton.jit
    def vcix_sfu_vexp_vsin_loop_kernel(x_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr, T: tl.constexpr):
        offs = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
        for t in range(0, T):
            x = tl.load(x_ptr + t * M * N + offs)
            e = pytorchsim.vcix("v.iv", opcode=3, imm=0, args=[x], layout=pytorchsim.lane_layout(1))
            y = pytorchsim.vcix("v.iv", opcode=2, imm=0, args=[e], layout=pytorchsim.lane_layout(1))
            tl.store(o_ptr + t * M * N + offs, y)

    return vcix_sfu_vexp_vsin_loop_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(T * M, N, generator=g, dtype=torch.float32) * 0.5}


def reference(inputs):
    import torch
    return {"o": torch.sin(torch.exp(inputs["x"]))}


SPEC = KernelSpec(
    name="vcix_sfu_vexp_vsin_loop_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "M": "constexpr", "N": "constexpr", "T": "constexpr"},
    constexprs={"M": M, "N": N, "T": T},
    args=[Arg("x", IN, "float32", (T * M, N)), Arg("o", OUT, "float32", (T * M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-4, atol=1e-5,
)
