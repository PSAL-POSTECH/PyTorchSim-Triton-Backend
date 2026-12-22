"""Rows of int8 weights times one f32 row, summed along K (a decode GEMV's loop): schedule_vpu_loads carries each
trip's two-register weight load a trip ahead and splits the eight-register f32 load into loads of two, and orders
the trip (no pytorchsim.load_schedule refusal on the loop).
Breaks if the carried load reads the wrong trip (the sums go wrong), or if the split or the order is lost."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, K = 256, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_29_row_dot_loads_scheduled_kernel(w_ptr, x_ptr, o_ptr, R: tl.constexpr, K: tl.constexpr):
        r = tl.arange(0, R)
        k = tl.arange(0, K)
        w = tl.load(w_ptr + r[:, None] * K + k[None, :]).to(tl.float32)
        x = tl.load(x_ptr + k)
        tl.store(o_ptr + r, tl.sum(w * x[None, :], 1))

    return loop_29_row_dot_loads_scheduled_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"w": torch.randint(-128, 128, (R, K), generator=g, dtype=torch.int8),
            "x": torch.randn(K, generator=g, dtype=torch.float32)}


def reference(inputs):
    return {"o": (inputs["w"].double() * inputs["x"].double()).sum(1).float()}


SPEC = KernelSpec(
    name="loop_29_row_dot_loads_scheduled_kernel", kernel=kernel,
    signature={"w_ptr": "*i8", "x_ptr": "*fp32", "o_ptr": "*fp32", "R": "constexpr", "K": "constexpr"},
    constexprs={"R": R, "K": K},
    args=[Arg("w", IN, "int8", (R, K)), Arg("x", IN, "float32", (K,)), Arg("o", OUT, "float32", (R,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-4, atol=1e-2,
    expect_ir_on={t: {"09-custom.mlir": {"pytorchsim.load_schedule": 0}, "11-kernel.s": {"vl8re32.v": 0}}
                  for t in ("tpuv6e", "tpuv3")},
)
