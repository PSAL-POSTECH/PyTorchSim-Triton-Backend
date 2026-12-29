"""A store of 32 columns over 8 addresses a row, masked to the 8 columns that a loaded number of the row picks. Breaks it:
the columns written 8 at a time whose second to fourth part reach into the next, where one address stands twice."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

ROWS, COLS, WIDTH = 16, 32, 8


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_picks_one_of_four_lanes_an_address_kernel(x_ptr, pick_ptr, o_ptr, s_ptr, ROWS: tl.constexpr,
                                                       COLS: tl.constexpr, WIDTH: tl.constexpr):
        row, col = tl.arange(0, ROWS), tl.arange(0, COLS)[None, :]
        x = tl.load(x_ptr + row[:, None] * COLS + col)
        picked = col // WIDTH == tl.load(pick_ptr + row)[:, None]
        at = row[:, None] * WIDTH + col % WIDTH
        tl.store(o_ptr + at, x, mask=picked)
        tl.store(s_ptr + at, x, mask=picked & (col >= WIDTH))

    return mask_picks_one_of_four_lanes_an_address_kernel


def make_inputs(torch, seed=0):
    return {"x": torch.randn((ROWS * COLS,), generator=torch.Generator().manual_seed(seed)),
            "pick": torch.arange(ROWS, dtype=torch.int32) * 7 % (COLS // WIDTH)}


def reference(inputs):
    import torch
    x, pick = inputs["x"].reshape(ROWS, COLS // WIDTH, WIDTH), inputs["pick"].long()
    o = x[torch.arange(ROWS), pick]
    return {"o": o.reshape(-1), "s": torch.where(pick[:, None] > 0, o, torch.zeros_like(o)).reshape(-1)}


SPEC = KernelSpec(
    name="mask_picks_one_of_four_lanes_an_address_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "pick_ptr": "*i32", "o_ptr": "*fp32", "s_ptr": "*fp32", "ROWS": "constexpr",
               "COLS": "constexpr", "WIDTH": "constexpr"},
    constexprs={"ROWS": ROWS, "COLS": COLS, "WIDTH": WIDTH},
    args=[Arg("x", IN, "float32", (ROWS * COLS,)), Arg("pick", IN, "int32", (ROWS,)),
          Arg("o", OUT, "float32", (ROWS * WIDTH,)), Arg("s", OUT, "float32", (ROWS * WIDTH,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
