"""A transpose of 32 tiles, whose tiles take the XLUs in turn and are pushed ahead of the pops of the ones before.

WHAT IT PINS. The pushes ahead stand before the loop that pops one tile of each XLU and pushes the next, and each
tile's result, a slot a lane, is popped whole: a pop off by one tile gives another head's values.

torch equivalent: x * 2.
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

HEADS, ROWS, COLS = 32, 128, 128


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def ops_xlu_transpose_ahead_kernel(x_ptr, o_ptr, HEADS: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
        h, r, c = tl.arange(0, HEADS), tl.arange(0, ROWS), tl.arange(0, COLS)
        at = h[:, None, None] * (ROWS * COLS) + r[None, :, None] * COLS + c[None, None, :]
        x = layout_constraint(tl.load(x_ptr + at) + 1, lane_layout((2, 0, 1)))
        tl.store(o_ptr + at, layout_constraint(x, lane_layout((1, 0, 2))) * 2)

    return ops_xlu_transpose_ahead_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-60, 60, (HEADS, ROWS, COLS), generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"o": (inputs["x"] + 1) * 2}


SPEC = KernelSpec(
    name="ops_xlu_transpose_ahead_kernel", kernel=kernel,
    signature={"x_ptr": "*bf16", "o_ptr": "*bf16", "HEADS": "constexpr", "ROWS": "constexpr", "COLS": "constexpr"},
    constexprs={"HEADS": HEADS, "ROWS": ROWS, "COLS": COLS},
    args=[Arg("x", IN, "bfloat16", (HEADS, ROWS, COLS)), Arg("o", OUT, "bfloat16", (HEADS, ROWS, COLS))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"3-target-specific.mlir": {'rs2 = 1 : i64': 128}},
)
