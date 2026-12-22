"""The absolute max of 12288 bf16 in a block of 16384 and the row divided by it and clamped (an fp8 activation
scale): its max loop reads 48 floats a trip, six
registers, a load schedule_vpu_loads has no equal halves for. Breaks if a piece of it is lost or misplaced."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N, BLOCK = 12288, 16384


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_30_six_register_load_kernel(x_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
        r = tl.arange(0, BLOCK)
        m = r < N
        x = tl.load(x_ptr + r, m, other=0.0).to(tl.float32)
        s = tl.max(tl.where(m, tl.abs(x), float("-inf")), 0) / 448.0
        tl.store(y_ptr + r, tl.minimum(tl.maximum(x / s, -448.0), 448.0), m)

    return loop_30_six_register_load_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, generator=g)
    x[N - 1] = 9.0
    return {"x": x.to(torch.bfloat16)}


def reference(inputs):
    x = inputs["x"].float()
    return {"y": (x / (x.abs().max() / 448.0)).clamp(-448.0, 448.0)}


SPEC = KernelSpec(
    name="loop_30_six_register_load_kernel", kernel=kernel,
    signature={"x_ptr": "*bf16", "y_ptr": "*fp32", "N": "constexpr", "BLOCK": "constexpr"},
    constexprs={"N": N, "BLOCK": BLOCK},
    args=[Arg("x", IN, "bfloat16", (N,)), Arg("y", OUT, "float32", (N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-4, atol=1e-4,
)
