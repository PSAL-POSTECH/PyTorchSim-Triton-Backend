"""A float multiply and the add of its product, in a kernel that lets them fuse: one fused multiply-add where the
machine has one (no vfmul left; llc names it vfmacc or vfmadd by its registers), two instructions where its
coprocessor block states tpu_vpu_fp_fma 0, as tpuv6e does (the v6e's vmul.f32 and vadd.f32).
Breaks if build stops reading the key."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N = 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_fma_per_machine_kernel(x_ptr, y_ptr, z_ptr, o_ptr, N: tl.constexpr):
        i = tl.arange(0, N)
        tl.store(o_ptr + i, tl.load(x_ptr + i) * tl.load(y_ptr + i) + tl.load(z_ptr + i))

    return ops_fma_per_machine_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(N, generator=g, dtype=torch.float32) for k in ("x", "y", "z")}


def reference(inputs):
    return {"o": inputs["x"] * inputs["y"] + inputs["z"]}


SPEC = KernelSpec(
    name="ops_fma_per_machine_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "z_ptr": "*fp32", "o_ptr": "*fp32", "N": "constexpr"},
    constexprs={"N": N},
    args=[Arg("x", IN, "float32", (N,)), Arg("y", IN, "float32", (N,)), Arg("z", IN, "float32", (N,)),
          Arg("o", OUT, "float32", (N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-6, atol=1e-6,
    expect_ir_on={"tpuv6e": {"11-kernel.s": {"vfmacc": 0, "vfmadd": 0}}, "tpuv3": {"11-kernel.s": {"vfmul": 0}}},
)
