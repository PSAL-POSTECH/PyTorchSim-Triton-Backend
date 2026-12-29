"""16 rows, 33 apart, of 4 elements taken 4 times over from the second on, `row * 33 + (col + 5) % 4`, each masked by a
loaded one. Breaks it: the 5 counted into every address, though it is taken modulo 4: the last row lies past the end."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

ROWS, COLS, OTHER = 16, 16, 7.0
STRIDE, START, WRAP = 33, 5, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_rows_that_begin_inside_a_wrap_kernel(x_ptr, m_ptr, o_ptr, ROWS: tl.constexpr, COLS: tl.constexpr,
                                                  STRIDE: tl.constexpr, START: tl.constexpr, WRAP: tl.constexpr,
                                                  OTHER: tl.constexpr):
        row = tl.arange(0, ROWS)[:, None]
        col = tl.arange(0, COLS)[None, :]
        keep = tl.load(m_ptr + row * COLS + col) > 0
        x = tl.load(x_ptr + row * STRIDE + (col + START) % WRAP, mask=keep, other=OTHER)
        tl.store(o_ptr + row * COLS + col, x)

    return mask_rows_that_begin_inside_a_wrap_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(((ROWS - 1) * STRIDE + WRAP,), generator=g),
            "m": torch.randint(0, 2, (ROWS * COLS,), generator=g).int()}


def reference(inputs):
    import torch
    row, col = torch.arange(ROWS)[:, None], torch.arange(COLS)[None, :]
    x = inputs["x"][row * STRIDE + (col + START) % WRAP]
    return {"o": torch.where(inputs["m"].reshape(ROWS, COLS) > 0, x, torch.tensor(OTHER)).reshape(-1)}


SPEC = KernelSpec(
    name="mask_rows_that_begin_inside_a_wrap_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "m_ptr": "*i32", "o_ptr": "*fp32", "ROWS": "constexpr", "COLS": "constexpr",
               "STRIDE": "constexpr", "START": "constexpr", "WRAP": "constexpr", "OTHER": "constexpr"},
    constexprs={"ROWS": ROWS, "COLS": COLS, "STRIDE": STRIDE, "START": START, "WRAP": WRAP, "OTHER": OTHER},
    args=[Arg("x", IN, "float32", ((ROWS - 1) * STRIDE + WRAP,)), Arg("m", IN, "int32", (ROWS * COLS,)),
          Arg("o", OUT, "float32", (ROWS * COLS,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
