"""Stores of 16 columns to four addresses a row, `col // 5`, and to one, masked to the rows a loaded flag holds. Breaks
it: a cut between columns that share an address, where the mask holds for all of them or none."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, INOUT

ROWS, COLS, RUN, RUNS = 64, 16, 5, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_rows_of_lanes_that_share_an_address_kernel(x_ptr, held_ptr, o_ptr, first_ptr, ROWS: tl.constexpr,
                                                        COLS: tl.constexpr, RUN: tl.constexpr, RUNS: tl.constexpr):
        row, col = tl.arange(0, ROWS), tl.arange(0, COLS)[None, :]
        held = (tl.load(held_ptr + row) > 0)[:, None]
        run = row[:, None] * RUNS + col // RUN
        tl.store(o_ptr + run, tl.load(x_ptr + run) * 2.0, mask=held)
        tl.store(first_ptr + row[:, None] + col * 0, tl.load(x_ptr + row[:, None] * RUNS + col * 0) + 1.0, mask=held)

    return mask_rows_of_lanes_that_share_an_address_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((ROWS * RUNS,), generator=g), "held": torch.arange(ROWS, dtype=torch.int32) % 3,
            "o": torch.randn((ROWS * RUNS,), generator=g), "first": torch.randn((ROWS,), generator=g)}


def reference(inputs):
    import torch
    x, held = inputs["x"].reshape(ROWS, RUNS), inputs["held"] > 0
    return {"o": torch.where(held[:, None], x * 2.0, inputs["o"].reshape(ROWS, RUNS)).reshape(-1),
            "first": torch.where(held, x[:, 0] + 1.0, inputs["first"])}


SPEC = KernelSpec(
    name="mask_rows_of_lanes_that_share_an_address_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "held_ptr": "*i32", "o_ptr": "*fp32", "first_ptr": "*fp32", "ROWS": "constexpr",
               "COLS": "constexpr", "RUN": "constexpr", "RUNS": "constexpr"},
    constexprs={"ROWS": ROWS, "COLS": COLS, "RUN": RUN, "RUNS": RUNS},
    args=[Arg("x", IN, "float32", (ROWS * RUNS,)), Arg("held", IN, "int32", (ROWS,)),
          Arg("o", INOUT, "float32", (ROWS * RUNS,)), Arg("first", INOUT, "float32", (ROWS,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
