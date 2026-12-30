"""A loop that transposes the tile it carries in every trip: neither layout of the tile serves the next trip, so one
conversion stays in the loop. Breaks if remove-layout-conversions carries one more copy of the tile around the loop in
each of its rounds and never ends (the compile times out), or if a trip reads the tile unturned (values)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

B, N, TRIPS = 2, 32, 3


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_turns_its_tile_in_every_trip(x_ptr, o_ptr, N: tl.constexpr, TRIPS: tl.constexpr):
        at = (tl.program_id(0) * N + tl.arange(0, N)[:, None]) * N + tl.arange(0, N)[None, :]
        a = tl.load(x_ptr + at)
        for _ in range(TRIPS):
            a = tl.trans(a) * 0.5 + 1.0
        tl.store(o_ptr + at, a)

    return loop_turns_its_tile_in_every_trip


def make_inputs(torch, seed=0):
    return {"x": torch.randn(B, N, N, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    a = inputs["x"]
    for _ in range(TRIPS):
        a = a.transpose(1, 2) * 0.5 + 1.0
    return {"o": a}


SPEC = KernelSpec(
    name="loop_turns_its_tile_in_every_trip", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "N": "constexpr", "TRIPS": "constexpr"},
    constexprs={"N": N, "TRIPS": TRIPS},
    args=[Arg("x", IN, "float32", (B, N, N)), Arg("o", OUT, "float32", (B, N, N))],
    grid=(B,), reference=reference, make_inputs=make_inputs, rtol=1e-6, atol=1e-6,
)
