"""x, 7 rows of 160 in the scratchpad (Arg.memory), after a row of ones, read by a tile of 8 rows of 256: what moves is
the tile from its second row on, its columns bounded inside the second lane round. Breaks if the copy of the lane rounds
starts at the first element of the buffer the tile is a part of: every row comes out one row early."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 7, 160


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_row_of_pad_before_part_of_its_lane_rounds(x_ptr, y_ptr, R: tl.constexpr,
                                                                           C: tl.constexpr):
        r, c = tl.arange(0, 8)[:, None], tl.arange(0, 256)[None, :]
        x = tl.load(x_ptr + (r - 1) * C + c, mask=(r >= 1) & (c < C), other=1.0)
        tl.store(y_ptr + r * C + c, -x, mask=c < C)

    return tile_scratchpad_argument_row_of_pad_before_part_of_its_lane_rounds


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)}


def reference(inputs):
    import torch
    return {"y": -torch.cat((torch.ones(1, C, dtype=torch.bfloat16), inputs["x"]))}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_row_of_pad_before_part_of_its_lane_rounds", kernel=kernel,
    signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "bfloat16", (R, C), SCRATCHPAD), Arg("y", OUT, "bfloat16", (R + 1, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
