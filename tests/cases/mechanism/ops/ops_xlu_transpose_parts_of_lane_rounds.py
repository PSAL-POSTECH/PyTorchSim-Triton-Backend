"""A transpose of 200 rows by 224 columns, neither a whole number of the 128 lanes.

WHAT IT PINS. The columns past the last whole lane round, and the rows past theirs, cross in tiles of their own, fewer
rows in or fewer lanes out: four tiles in all, and no element is moved by itself.

torch equivalent: (x + 1) * 2.
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

ROWS, COLS = 200, 224


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def ops_xlu_transpose_parts_of_lane_rounds_kernel(x_ptr, o_ptr, ROWS: tl.constexpr, COLS: tl.constexpr):
        r, c = tl.arange(0, 256), tl.arange(0, 256)
        at, held = r[:, None] * COLS + c[None, :], (r[:, None] < ROWS) & (c[None, :] < COLS)
        x = layout_constraint(tl.load(x_ptr + at, held, other=0) + 1, lane_layout((0, 1)))
        tl.store(o_ptr + at, layout_constraint(x, lane_layout((1, 0))) * 2, held)

    return ops_xlu_transpose_parts_of_lane_rounds_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-1000, 1000, (ROWS, COLS), generator=g).to(torch.float32)}


def reference(inputs):
    return {"o": (inputs["x"] + 1) * 2}


SPEC = KernelSpec(
    name="ops_xlu_transpose_parts_of_lane_rounds_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "ROWS": "constexpr", "COLS": "constexpr"},
    constexprs={"ROWS": ROWS, "COLS": COLS},
    args=[Arg("x", IN, "float32", (ROWS, COLS)), Arg("o", OUT, "float32", (ROWS, COLS))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
