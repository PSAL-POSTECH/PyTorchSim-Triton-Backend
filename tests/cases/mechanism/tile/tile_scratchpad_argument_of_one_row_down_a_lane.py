"""One row of 90 elements down a lane of the scratchpad, 96 with its padding, read by a tile of 128 rows of 128. Breaks
if the slot is seen past its rows where the row alone that the tile has is not the longest step."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, B, E = 1, 128, 90


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim as pytorchsim_extra

    @triton.jit
    def tile_scratchpad_argument_of_one_row_down_a_lane(x_ptr, y_ptr, N: tl.constexpr, B: tl.constexpr, E: tl.constexpr):
        r = tl.program_id(0) * B + tl.arange(0, B)[:, None]
        c = tl.arange(0, B)[None, :]
        x = tl.load(x_ptr + r * E + c, mask=(r < N) & (c < E), other=-99)
        x = pytorchsim_extra.layout_constraint(x, pytorchsim_extra.lane_layout((1, 0)))
        x = pytorchsim_extra.layout_constraint(x, pytorchsim_extra.lane_layout((0, 1)))
        tl.store(y_ptr + r * B + c, x + 1, mask=r < N)

    return tile_scratchpad_argument_of_one_row_down_a_lane


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(0, 1 << 30, (N, E), generator=g, dtype=torch.int32)}


def reference(inputs):
    import torch
    return {"y": torch.nn.functional.pad(inputs["x"], (0, B - E), value=-99) + 1}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_of_one_row_down_a_lane", kernel=kernel,
    signature={"x_ptr": "*i32", "y_ptr": "*i32", "N": "constexpr", "B": "constexpr", "E": "constexpr"},
    constexprs={"N": N, "B": B, "E": E},
    args=[Arg("x", IN, "int32", (N, E), SCRATCHPAD, sizes=(E, 1), strides=(1, 1), assigned=True),
          Arg("y", OUT, "int32", (N, B))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
