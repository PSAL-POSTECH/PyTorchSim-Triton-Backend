"""Pins the element order of a one-dimensional tile laid out lane-major: [1024] over 128 lanes leaves lane l the
run [8l, 8l + 8), and out[i] = x[i] + i adds each element its own position. Breaks if a target reads lane l,
trip t as any element but 8l + t (the lane-minor order would add t*128 + l)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N = 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def lane_major_position_value(x_ptr, y_ptr, N: tl.constexpr):
        r = tl.arange(0, N)
        tl.store(y_ptr + r, tl.load(x_ptr + r) + r.to(tl.float32))

    return lane_major_position_value


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(N, generator=g, dtype=torch.float32)}


def reference(inputs):
    import torch
    return {"y": inputs["x"] + torch.arange(N, dtype=torch.float32)}


SPEC = KernelSpec(
    name="lane_major_position_value", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr"},
    constexprs={"N": N},
    args=[Arg("x", IN, "float32", (N,)), Arg("y", OUT, "float32", (N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
