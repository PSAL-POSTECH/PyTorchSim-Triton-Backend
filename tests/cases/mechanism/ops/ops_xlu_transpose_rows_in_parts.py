"""A transpose of rows computed in parts, row q * 16 + p at (p, q): the rows of one tile lie 8 apart in each lane, 16 of
them, then one on.

torch equivalent: (x + 1) * 2.
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

PARTS, ROWS, COLS = 16, 8, 128


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def ops_xlu_transpose_rows_in_parts_kernel(x_ptr, o_ptr, PARTS: tl.constexpr, ROWS: tl.constexpr,
                                               COLS: tl.constexpr):
        p, q, c = tl.arange(0, PARTS), tl.arange(0, ROWS), tl.arange(0, COLS)
        at = (q[None, :, None] * PARTS + p[:, None, None]) * COLS + c[None, None, :]
        x = layout_constraint(tl.load(x_ptr + at) + 1, lane_layout((2, 0, 1)))
        x = layout_constraint(x.permute(1, 0, 2).reshape(PARTS * ROWS, COLS), lane_layout((0, 1)))
        tl.store(o_ptr + tl.arange(0, PARTS * ROWS)[:, None] * COLS + c[None, :], x * 2)

    return ops_xlu_transpose_rows_in_parts_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-60, 60, (PARTS * ROWS, COLS), generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"o": (inputs["x"] + 1) * 2}


SPEC = KernelSpec(
    name="ops_xlu_transpose_rows_in_parts_kernel", kernel=kernel,
    signature={"x_ptr": "*bf16", "o_ptr": "*bf16", "PARTS": "constexpr", "ROWS": "constexpr", "COLS": "constexpr"},
    constexprs={"PARTS": PARTS, "ROWS": ROWS, "COLS": COLS},
    args=[Arg("x", IN, "bfloat16", (PARTS * ROWS, COLS)), Arg("o", OUT, "bfloat16", (PARTS * ROWS, COLS))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
