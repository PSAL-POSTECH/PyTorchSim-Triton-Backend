"""x, a row of 256 in the scratchpad (Arg.memory), read 128 columns at a time from column 64: the tile starts in lane
64 and goes on in the next lane round, so it is no view of the slot, nor one turned over the lanes. Refused by name."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec
from pytorchsim_triton_compiler.contract.stop import Reason, Stop

N = 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_off_lane_0(x_ptr, y_ptr, N: tl.constexpr):
        at = tl.arange(0, N)
        tl.store(y_ptr + at, tl.load(x_ptr + 64 + at) * 2.0)

    return tile_scratchpad_argument_off_lane_0


def make_inputs(torch, seed=0):
    return {"x": torch.randn(2 * N, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"][64:64 + N] * 2.0}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_off_lane_0", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr"}, constexprs={"N": N},
    args=[Arg("x", IN, "float32", (2 * N,), SCRATCHPAD), Arg("y", OUT, "float32", (N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    expect="refuse", expect_why="a tile that starts in lane 64 of a scratchpad argument is no view of its slot",
    expect_stop=Stop("target-independent", Reason.SCRATCHPAD_ARGUMENT),
)
