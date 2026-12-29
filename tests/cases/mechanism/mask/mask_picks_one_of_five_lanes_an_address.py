"""A store of 8 columns over 2 addresses a row, `col // 5`, masked to the column of each that a loaded number of the row
picks. Breaks it: the columns, which the 5 does not divide, written at once: what one holds lands on the picked one."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, INOUT

ROWS, COLS, RUN = 32, 8, 5


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_picks_one_of_five_lanes_an_address_kernel(x_ptr, pick_ptr, o_ptr, ROWS: tl.constexpr, COLS: tl.constexpr,
                                                       RUN: tl.constexpr):
        row, col = tl.arange(0, ROWS), tl.arange(0, COLS)[None, :]
        x = tl.load(x_ptr + row[:, None] * COLS + col)
        picked = col % RUN == tl.load(pick_ptr + row)[:, None]
        tl.store(o_ptr + row[:, None] * COLS + col // RUN, x, mask=picked)

    return mask_picks_one_of_five_lanes_an_address_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((ROWS * COLS,), generator=g), "o": torch.randn((ROWS * COLS,), generator=g),
            "pick": torch.arange(ROWS, dtype=torch.int32) % (COLS - RUN)}


def reference(inputs):
    import torch
    x, o, pick = inputs["x"].reshape(ROWS, COLS), inputs["o"].reshape(ROWS, COLS).clone(), inputs["pick"].long()
    for run in range(2):
        o[:, run] = x[torch.arange(ROWS), run * RUN + pick]
    return {"o": o.reshape(-1)}


SPEC = KernelSpec(
    name="mask_picks_one_of_five_lanes_an_address_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "pick_ptr": "*i32", "o_ptr": "*fp32", "ROWS": "constexpr", "COLS": "constexpr",
               "RUN": "constexpr"},
    constexprs={"ROWS": ROWS, "COLS": COLS, "RUN": RUN},
    args=[Arg("x", IN, "float32", (ROWS * COLS,)), Arg("pick", IN, "int32", (ROWS,)),
          Arg("o", INOUT, "float32", (ROWS * COLS,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
