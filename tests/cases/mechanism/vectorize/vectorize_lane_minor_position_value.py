"""Pins the element order of a one-dimensional tile left lane-minor: a loop of [1024] blocks over 3000 elements,
whose bound the depth does not divide, keeps TritonGPU's order (lane l, trip t is element 128t + l), so a lane's
run is strided in the tile, and out[i] = x[i] + i adds each element its own position. Breaks if a target reads a
lane's run in any other order."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N, BLOCK = 3000, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def lane_minor_position_value(x_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
        for off in range(0, N, BLOCK):
            r = off + tl.arange(0, BLOCK)
            m = r < N
            tl.store(y_ptr + r, tl.load(x_ptr + r, mask=m) + r.to(tl.float32), mask=m)

    return lane_minor_position_value


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(N, generator=g, dtype=torch.float32)}


def reference(inputs):
    import torch
    return {"y": inputs["x"] + torch.arange(N, dtype=torch.float32)}


SPEC = KernelSpec(
    name="lane_minor_position_value", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr", "BLOCK": "constexpr"},
    constexprs={"N": N, "BLOCK": BLOCK},
    args=[Arg("x", IN, "float32", (N,)), Arg("y", OUT, "float32", (N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
