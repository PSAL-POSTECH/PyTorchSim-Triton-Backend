"""Rows of a table in the scratchpad (Arg.memory) taken at an index one past the row before, from column 512 of 1024 on.
Breaks if the offset's rows or columns are lost, or the part of a row is copied from the slot first."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, R, C, B = 32, 16, 1024, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_gathered_from_a_column(i_ptr, x_ptr, y_ptr, C: tl.constexpr, R: tl.constexpr,
                                                             B: tl.constexpr):
        row, column = tl.arange(0, R)[:, None], tl.arange(0, B)[None, :]
        i = tl.load(i_ptr + row)
        tl.store(y_ptr + row * B + column, tl.load(x_ptr + i * C + (C + 2 * B) + column) + 1)

    return tile_scratchpad_argument_rows_gathered_from_a_column


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"i": torch.randint(0, N - 1, (R,), generator=g), "x": torch.randn(N, C, generator=g),
            "y": torch.zeros(R, B)}


def reference(inputs):
    return {"y": inputs["x"][inputs["i"] + 1, 2 * B:3 * B] + 1}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_gathered_from_a_column", kernel=kernel,
    signature={"i_ptr": "*i64", "x_ptr": "*fp32", "y_ptr": "*fp32", "C": "constexpr", "R": "constexpr",
               "B": "constexpr"},
    constexprs={"C": C, "R": R, "B": B},
    args=[Arg("i", IN, "int64", (R,)), Arg("x", IN, "float32", (N, C), SCRATCHPAD), Arg("y", OUT, "float32", (R, B))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.gather": 1, "pytorchsim.convert_layout": 0,
                                             "memref.alloc": 3}},
)
