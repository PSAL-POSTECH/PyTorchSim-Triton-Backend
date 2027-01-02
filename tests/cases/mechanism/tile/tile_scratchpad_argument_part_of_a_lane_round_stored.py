"""The first 8 elements of 300 rows stored into the first 2400 of 2560 elements of a slot: the last lane round stored has
12 of its 16 rows, and the other 4 are elements of the slot. Breaks if the store is taken for one that ends in padding."""
from pytorchsim_triton_compiler.contract.kernel_spec import INOUT, IN, SCRATCHPAD, Arg, KernelSpec
from pytorchsim_triton_compiler.contract.stop import Reason, Stop

N, C, K, B, Y = 300, 384, 8, 512, 2560


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_part_of_a_lane_round_stored(x_ptr, y_ptr, N: tl.constexpr, C: tl.constexpr,
                                                        K: tl.constexpr, B: tl.constexpr):
        r, k = tl.arange(0, B)[:, None], tl.arange(0, K)[None, :]
        x = tl.load(x_ptr + r * C + k, mask=r < N)
        tl.store(y_ptr + r * K + k, x + 1, mask=r < N)

    return tile_scratchpad_argument_part_of_a_lane_round_stored


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((N, C), generator=g), "y": torch.randn(Y, generator=g)}


def reference(inputs):
    y = inputs["y"].clone()
    y[:N * K] = (inputs["x"][:, :K] + 1).reshape(-1)
    return {"y": y}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_part_of_a_lane_round_stored", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr", "C": "constexpr", "K": "constexpr",
               "B": "constexpr"},
    constexprs={"N": N, "C": C, "K": K, "B": B},
    args=[Arg("x", IN, "float32", (N, C), SCRATCHPAD), Arg("y", INOUT, "float32", (Y,), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    expect="refuse", expect_stop=Stop("target-independent", Reason.SCRATCHPAD_ARGUMENT),
    expect_why="a store of a part of a lane round across the lanes, whose other elements the slot keeps")
