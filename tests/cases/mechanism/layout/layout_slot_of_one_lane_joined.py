"""f32[64,32,1] in lane 0 joined behind the 63 columns of f32[64,32,63], as XLA's pad and maximum do. Breaks if the part
of one lane is not given to the lane it is joined at."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

ROWS, COLS, WIDTH = 32, 64, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def layout_slot_of_one_lane_joined(x_ptr, y_ptr, o_ptr, ROWS: tl.constexpr, COLS: tl.constexpr,
                                       WIDTH: tl.constexpr):
        r, c = tl.arange(0, ROWS)[:, None, None], tl.arange(0, COLS)[None, :, None]
        w, row = tl.arange(0, WIDTH)[None, None, :], r * COLS + c
        x = tl.load(x_ptr + row * (WIDTH - 1) + w, mask=w < WIDTH - 1, other=0.0)
        y = tl.load(y_ptr + tl.broadcast_to(row, [ROWS, COLS, WIDTH]), mask=w >= WIDTH - 1, other=0.0)
        tl.store(o_ptr + row * WIDTH + w, tl.where(w < WIDTH - 1, x, y))

    return layout_slot_of_one_lane_joined


def make_inputs(torch, seed=0):
    made = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(ROWS, COLS, WIDTH - 1, generator=made), "y": torch.randn(ROWS, COLS, generator=made)}


def reference(inputs):
    import torch
    return {"o": torch.cat([inputs["x"], inputs["y"][..., None]], 2)}


SPEC = KernelSpec(
    name="layout_slot_of_one_lane_joined", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "o_ptr": "*fp32", "ROWS": "constexpr", "COLS": "constexpr",
               "WIDTH": "constexpr"},
    constexprs={"ROWS": ROWS, "COLS": COLS, "WIDTH": WIDTH},
    args=[Arg("x", IN, "float32", (ROWS, COLS, WIDTH - 1), SCRATCHPAD, sizes=(COLS, ROWS, WIDTH - 1),
              strides=(WIDTH - 1, COLS * (WIDTH - 1), 1), assigned=True),
          Arg("y", IN, "float32", (ROWS, COLS), SCRATCHPAD, sizes=(COLS, ROWS, 1), strides=(1, COLS, 1), assigned=True),
          Arg("o", OUT, "float32", (ROWS, COLS, WIDTH), SCRATCHPAD, sizes=(COLS, ROWS, WIDTH),
              strides=(WIDTH, COLS * WIDTH, 1), assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
