"""An f32 tile through the EUP (exp: the dialect's eup.push / eup.pop) and, beside it, an instruction no unit of the
tpuv6e machine declares, by the generic call: sf.vc.v.iv 2 with the field at 19:15 = 5 (the special functions take
0..3 of that field, the misc unit's unpacks 8 / 9: units/eup.py, units/misc.py). The generic scheduler took such a
call as a refusal; it is opaque now (scheduler.OPAQUE_DOC): the kernel compiles, the instruction kept in program
order against the EUP's ops and memory. Compile only: what the instruction computes is no declaration's and the
v6e model's units do not name it, so there is no reference to check a run against."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N = 8, 128


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim

    @triton.jit
    def opaque_call_kernel(x_ptr, o_ptr, y_ptr, M: tl.constexpr, N: tl.constexpr):
        offs = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
        x = tl.load(x_ptr + offs)
        tl.store(o_ptr + offs, tl.exp(x))
        y = pytorchsim.vcix("v.iv", opcode=2, imm=5, args=[x], layout=pytorchsim.lane_layout(1))
        tl.store(y_ptr + offs, y)

    return opaque_call_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M, N, generator=g, dtype=torch.float32)}


def reference(inputs):
    raise NotImplementedError("opaque_call: compile only -- the instruction's result is not declared anywhere")


SPEC = KernelSpec(
    name="opaque_call_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "y_ptr": "*fp32", "M": "constexpr", "N": "constexpr"},
    constexprs={"M": M, "N": N},
    args=[Arg("x", IN, "float32", (M, N)), Arg("o", OUT, "float32", (M, N)), Arg("y", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-4, atol=1e-5,
)
