"""Sums over 8 strips of 17 columns each, 4 strips by 6 columns a tile of 512 channels, of a tensor of 320 channels in
the scratchpad, whose strips, columns and channels are the rows of a lane. Breaks if the last tile's channels lose their
bound, as it runs past the lane's last row in the last column but not one column past that."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

ROWS, STRIPS, COLUMNS, CHANNELS, BLOCK = 128, 8, 17, 320, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_kept_by_rows_at_the_end_of_their_lane(x_ptr, y_ptr, ROWS: tl.constexpr, STRIPS: tl.constexpr,
                                                   COLUMNS: tl.constexpr, CHANNELS: tl.constexpr, BLOCK: tl.constexpr):
        c = tl.arange(0, BLOCK)[:, None, None, None]
        r = tl.arange(0, ROWS)[None, :, None, None]
        total = tl.full((BLOCK, ROWS, 1, 1), 0.0, tl.float32)
        for strip in range(0, STRIPS, 4):
            s = (strip + tl.arange(0, 4))[None, None, :, None]
            for column in range(0, COLUMNS, 6):
                w = (column + tl.arange(0, 8))[None, None, None, :]
                inside = (w < COLUMNS) & (w < column + 6)
                at = c + CHANNELS * w + CHANNELS * COLUMNS * s + CHANNELS * COLUMNS * STRIPS * r
                x = tl.load(x_ptr + at, (c < CHANNELS) & inside, other=0.0).to(tl.float32)
                total += tl.sum(tl.sum(x, 3, keep_dims=True), 2, keep_dims=True)
        y = tl.sum(total.reshape(BLOCK, ROWS), 1)
        tl.store(y_ptr + tl.arange(0, BLOCK), y, tl.arange(0, BLOCK) < CHANNELS)

    return mask_kept_by_rows_at_the_end_of_their_lane


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-4, 5, (ROWS, STRIPS, COLUMNS, CHANNELS), generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"y": inputs["x"].float().sum((0, 1, 2))}


SPEC = KernelSpec(
    name="mask_kept_by_rows_at_the_end_of_their_lane", kernel=kernel,
    signature={"x_ptr": "*bf16", "y_ptr": "*fp32", "ROWS": "constexpr", "STRIPS": "constexpr", "COLUMNS": "constexpr",
               "CHANNELS": "constexpr", "BLOCK": "constexpr"},
    constexprs={"ROWS": ROWS, "STRIPS": STRIPS, "COLUMNS": COLUMNS, "CHANNELS": CHANNELS, "BLOCK": BLOCK},
    args=[Arg("x", IN, "bfloat16", (ROWS, STRIPS, COLUMNS, CHANNELS), SCRATCHPAD,
              sizes=(STRIPS, COLUMNS, CHANNELS, ROWS),
              strides=(COLUMNS * CHANNELS, CHANNELS, 1, STRIPS * COLUMNS * CHANNELS)),
          Arg("y", OUT, "float32", (CHANNELS,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
