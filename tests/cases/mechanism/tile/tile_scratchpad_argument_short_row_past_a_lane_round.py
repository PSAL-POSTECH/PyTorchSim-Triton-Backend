"""Rows of 64 columns of x, in the scratchpad with a row over the lanes, read by a tile of 256 masked at 64, as the short
operand of a concatenation: its second lane round holds the pad alone. Breaks if the tile's length and not its bound must
fit a row."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

S, H, C, D = 64, 4, 256, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_short_row_past_a_lane_round(
            x_ptr, y_ptr, S: tl.constexpr, H: tl.constexpr, C: tl.constexpr, D: tl.constexpr):
        row = tl.arange(0, S)[:, None, None]
        head = tl.arange(0, H)[None, :, None]
        column = tl.arange(0, C)[None, None, :]
        x = tl.load(x_ptr + row * D + head * S * D + column, mask=column < D, other=0.0)
        tl.store(y_ptr + row * H * C + head * C + column, x * 2.0)

    return tile_scratchpad_argument_short_row_past_a_lane_round


def make_inputs(torch, seed=0):
    return {"x": torch.randn(H * S, D, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    import torch
    x = inputs["x"].reshape(H, S, D).transpose(0, 1) * 2.0
    return {"y": torch.nn.functional.pad(x, (0, C - D))}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_short_row_past_a_lane_round", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", **{k: "constexpr" for k in ("S", "H", "C", "D")}},
    constexprs={"S": S, "H": H, "C": C, "D": D},
    args=[Arg("x", IN, "float32", (H * S, D), SCRATCHPAD, sizes=(H, S, D)), Arg("y", OUT, "float32", (S, H, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=0, atol=0,
)
