"""Columns 64 to 256 of each head of x, in the scratchpad with a row's two heads over the lanes, read by a tile of 256
masked at 192: each part of it in one lane round of the slot and one of the tile is carried across the lanes. Breaks if
a tile off lane 0 must fit the lanes, or one that fills a round of itself is taken from that round of the slot."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

S, H, C, FIRST = 64, 2, 256, 64
N = C - FIRST


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_off_lane_0_past_a_lane_round(
            x_ptr, y_ptr, S: tl.constexpr, H: tl.constexpr, C: tl.constexpr, FIRST: tl.constexpr, N: tl.constexpr):
        row = tl.arange(0, S)[:, None, None]
        head = tl.arange(0, H)[None, :, None]
        column = tl.arange(0, C)[None, None, :]
        x = tl.load(x_ptr + FIRST + row * H * C + head * C + column, mask=column < N, other=0.0)
        tl.store(y_ptr + head * S * N + row * N + column, x * 2.0, mask=column < N)

    return tile_scratchpad_argument_off_lane_0_past_a_lane_round


def make_inputs(torch, seed=0):
    return {"x": torch.randn(S, H * C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": (inputs["x"].reshape(S, H, C)[..., FIRST:] * 2.0).transpose(0, 1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_off_lane_0_past_a_lane_round", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32",
               **{k: "constexpr" for k in ("S", "H", "C", "FIRST", "N")}},
    constexprs={"S": S, "H": H, "C": C, "FIRST": FIRST, "N": N},
    args=[Arg("x", IN, "float32", (S, H * C), SCRATCHPAD), Arg("y", OUT, "float32", (H, S, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.convert_layout": 3}},
)
