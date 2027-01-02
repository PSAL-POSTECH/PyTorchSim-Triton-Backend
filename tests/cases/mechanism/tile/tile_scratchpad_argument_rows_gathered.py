"""Rows of a table in the scratchpad (Arg.memory) taken in the order an index in DRAM gives, some twice. Breaks if a
load at an index per row is refused, moves its rows onto the lanes first, or takes another lane round of a long row."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, R, C = 32, 16, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_gathered(i_ptr, x_ptr, y_ptr, N: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
        row, column = tl.arange(0, R)[:, None], tl.arange(0, C)[None, :]
        i = tl.load(i_ptr + row)
        x = tl.load(x_ptr + tl.where(i < 0, i + N, i) * C + column)
        tl.store(y_ptr + row * C + column, x + 1)

    return tile_scratchpad_argument_rows_gathered


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"i": torch.randint(-N, N, (R,), generator=g), "x": torch.randn(N, C, generator=g), "y": torch.zeros(R, C)}


def reference(inputs):
    import torch
    return {"y": inputs["x"][inputs["i"]] + 1}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_gathered", kernel=kernel,
    signature={"i_ptr": "*i64", "x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr", "R": "constexpr",
               "C": "constexpr"},
    constexprs={"N": N, "R": R, "C": C},
    args=[Arg("i", IN, "int64", (R,)), Arg("x", IN, "float32", (N, C), SCRATCHPAD), Arg("y", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.gather": 1, "pytorchsim.convert_layout": 0}},
)
