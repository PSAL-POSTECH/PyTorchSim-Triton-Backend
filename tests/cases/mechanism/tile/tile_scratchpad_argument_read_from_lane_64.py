"""x, 32 rows of 384 in the scratchpad (Arg.memory), read 64 columns at a time from column 192: the tile starts in lane 64
of the second lane round and ends in that round, so it is the slot's elements 64 lanes further on. Breaks if they are not
moved to the lanes the tile has them in, or are taken from another round."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, W, C = 32, 384, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_read_from_lane_64(x_ptr, y_ptr, R: tl.constexpr, W: tl.constexpr, C: tl.constexpr):
        r, c = tl.arange(0, R)[:, None], tl.arange(0, C)[None, :]
        tl.store(y_ptr + r * C + c, tl.load(x_ptr + r * W + 192 + c) * 2.0)

    return tile_scratchpad_argument_read_from_lane_64


def make_inputs(torch, seed=0):
    return {"x": torch.randn((R, W), generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"][:, 192:192 + C] * 2.0}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_read_from_lane_64", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "W": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "W": W, "C": C},
    args=[Arg("x", IN, "float32", (R, W), SCRATCHPAD), Arg("y", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
