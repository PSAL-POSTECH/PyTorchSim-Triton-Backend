"""Columns 3 to 7 of a tile whose column `c` is column `c * 5 % 32` of the tensor, loaded and stored: column 7 is back at
column 3. Breaks it: the mask's extent, 5, read as its end, which leaves the wrap past the mask."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

GRID, ROWS, COLS, LOW, HIGH, OTHER = 2, 16, 32, 3, 8, 7.0


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_two_ends_across_a_wrap_kernel(x_ptr, a_ptr, b_ptr, ROWS: tl.constexpr, COLS: tl.constexpr,
                                           LOW: tl.constexpr, HIGH: tl.constexpr, OTHER: tl.constexpr):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)[:, None]
        col = tl.arange(0, COLS)[None, :]
        inside = (col >= LOW) & (col < HIGH)
        there = row * COLS + (col * 5) % COLS
        tl.store(a_ptr + row * COLS + col, tl.load(x_ptr + there, mask=inside, other=OTHER))
        tl.store(b_ptr + there, tl.load(x_ptr + row * COLS + col), mask=inside)

    return mask_two_ends_across_a_wrap_kernel


def make_inputs(torch, seed=0):
    return {"x": torch.randn((GRID * ROWS * COLS,), generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    import torch
    x = inputs["x"].reshape(-1, COLS)
    col = torch.arange(LOW, HIGH)
    a, b = torch.full_like(x, OTHER), torch.zeros_like(x)
    a[:, col] = x[:, col * 5 % COLS]
    b[:, col * 5 % COLS] = x[:, col]
    return {"a": a.reshape(-1), "b": b.reshape(-1)}


SPEC = KernelSpec(
    name="mask_two_ends_across_a_wrap_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "a_ptr": "*fp32", "b_ptr": "*fp32", "ROWS": "constexpr", "COLS": "constexpr",
               "LOW": "constexpr", "HIGH": "constexpr", "OTHER": "constexpr"},
    constexprs={"ROWS": ROWS, "COLS": COLS, "LOW": LOW, "HIGH": HIGH, "OTHER": OTHER},
    args=[Arg("x", IN, "float32", (GRID * ROWS * COLS,)), Arg("a", OUT, "float32", (GRID * ROWS * COLS,)),
          Arg("b", OUT, "float32", (GRID * ROWS * COLS,))],
    grid=(GRID,), reference=reference, make_inputs=make_inputs,
)
