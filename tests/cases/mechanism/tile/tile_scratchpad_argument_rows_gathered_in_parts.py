"""Rows of a table in the scratchpad (Arg.memory) taken at an index, a half of their columns a turn of a loop. Breaks if
a part at a loop's offset is refused, copied from the slot first, or read from another lane round or row of it."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, R, C, B = 32, 16, 1024, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_gathered_in_parts(i_ptr, x_ptr, y_ptr, C: tl.constexpr, R: tl.constexpr,
                                                        B: tl.constexpr):
        row = tl.arange(0, R)[:, None]
        for start in range(0, C, B):
            column = start + tl.arange(0, B)[None, :]
            i = tl.load(i_ptr + row)
            tl.store(y_ptr + row * C + column, tl.load(x_ptr + i * C + column) + 1)

    return tile_scratchpad_argument_rows_gathered_in_parts


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"i": torch.randint(0, N, (R,), generator=g), "x": torch.randn(N, C, generator=g), "y": torch.zeros(R, C)}


def reference(inputs):
    return {"y": inputs["x"][inputs["i"]] + 1}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_gathered_in_parts", kernel=kernel,
    signature={"i_ptr": "*i64", "x_ptr": "*fp32", "y_ptr": "*fp32", "C": "constexpr", "R": "constexpr",
               "B": "constexpr"},
    constexprs={"C": C, "R": R, "B": B},
    args=[Arg("i", IN, "int64", (R,)), Arg("x", IN, "float32", (N, C), SCRATCHPAD), Arg("y", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.gather": 1, "pytorchsim.convert_layout": 0,
                                             "memref.alloc": 3}},
)
