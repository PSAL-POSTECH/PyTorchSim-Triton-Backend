"""A transpose out of 32 of the 128 lanes whose tiles each land in two runs of a lane's rows.

WHAT IT PINS. The columns are read as two halves with the heads between them, so a tile's 32 slots go to 16 rows here
and 16 rows further on. It is still one transpose a tile, not a permute of every 8 elements.

torch equivalent: (x + 1).view(HEADS, ROWS, 2, COLS // 2) * 2.
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

HEADS, ROWS, COLS = 16, 128, 32


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def ops_xlu_transpose_into_runs_of_rows_kernel(x_ptr, o_ptr, HEADS: tl.constexpr, ROWS: tl.constexpr,
                                                   COLS: tl.constexpr):
        h, r, c = tl.arange(0, HEADS), tl.arange(0, ROWS), tl.arange(0, COLS)
        at = h[:, None, None] * (ROWS * COLS) + r[None, :, None] * COLS + c[None, None, :]
        x = layout_constraint(tl.load(x_ptr + at) + 1, lane_layout((2, 0, 1)))
        halves = tl.reshape(x, (HEADS, ROWS, 2, COLS // 2))
        out = layout_constraint(halves, lane_layout((1, 2, 0, 3))) * 2
        tl.store(o_ptr + at, tl.reshape(out, (HEADS, ROWS, COLS)))

    return ops_xlu_transpose_into_runs_of_rows_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-1000, 1000, (HEADS, ROWS, COLS), generator=g).to(torch.float32)}


def reference(inputs):
    return {"o": (inputs["x"] + 1) * 2}


SPEC = KernelSpec(
    name="ops_xlu_transpose_into_runs_of_rows_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "HEADS": "constexpr", "ROWS": "constexpr", "COLS": "constexpr"},
    constexprs={"HEADS": HEADS, "ROWS": ROWS, "COLS": COLS},
    args=[Arg("x", IN, "float32", (HEADS, ROWS, COLS)), Arg("o", OUT, "float32", (HEADS, ROWS, COLS))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"passes/3-target-specific/05-tpu-lower-convert-layout.mlir": {'mode = "permute"': 0}},
)
