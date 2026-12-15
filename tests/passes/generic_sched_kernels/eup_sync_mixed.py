"""An f32 tile through the EUP twice: exp pushed and popped (the dialect's eup.push / eup.pop), and sin by its
instruction through the generic call (sf.vc.v.iv 2, field 0: a sync op of the same unit). torch: exp(x) + sin(x)."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N = 64, 128


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim

    @triton.jit
    def eup_sync_mixed_kernel(x_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr):
        offs = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
        x = tl.load(x_ptr + offs)
        s = pytorchsim.vcix("v.iv", opcode=2, imm=0, args=[x], layout=pytorchsim.lane_layout(1))
        tl.store(o_ptr + offs, tl.exp(x) + s)

    return eup_sync_mixed_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M, N, generator=g, dtype=torch.float32)}


def reference(inputs):
    x = inputs["x"]
    return {"o": x.exp() + x.sin()}


SPEC = KernelSpec(
    name="eup_sync_mixed_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "M": "constexpr", "N": "constexpr"},
    constexprs={"M": M, "N": N},
    args=[Arg("x", IN, "float32", (M, N)), Arg("o", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-4, atol=1e-5,
)
