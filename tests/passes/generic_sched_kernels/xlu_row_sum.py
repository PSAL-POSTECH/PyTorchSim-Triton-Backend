"""A sum over each row of an 8x128 f32 tile, lanes on axis 1: tl.sum across the lanes, which the tpu target lowers to
the cross-lane unit (pytorchsim_tpu.xlu.push_reduce / xlu.pop; convert-to-vcix writes them as sf.vc.ivv 2 and
sf.vc.v.i 1). On a tpuv6e machine the XLU is declared and this compiles under the generic scheduler. On a machine
whose model has another unit in the XLU's place (pytorchsim_tpurdu: the reduce unit occupies sf.vc.iv 3 and
sf.vc.v.i 1) these ops are not opaque but a clash -- the machine would run the XLU's pop as the reduce unit's -- and
the generic scheduler refuses the kernel (scheduler.Sched.clash). torch: x.sum(1)."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N = 8, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def xlu_row_sum_kernel(x_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr):
        offs = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
        x = tl.load(x_ptr + offs)
        tl.store(o_ptr + tl.arange(0, M), tl.sum(x, axis=1))

    return xlu_row_sum_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M, N, generator=g, dtype=torch.float32)}


def reference(inputs):
    return {"o": inputs["x"].sum(1)}


SPEC = KernelSpec(
    name="xlu_row_sum_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "M": "constexpr", "N": "constexpr"},
    constexprs={"M": M, "N": N},
    args=[Arg("x", IN, "float32", (M, N)), Arg("o", OUT, "float32", (M,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-4, atol=1e-4,
)
