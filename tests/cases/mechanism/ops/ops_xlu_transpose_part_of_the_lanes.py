"""A transpose out of 32 of the 128 lanes: a tile reads 32 slots of a result of one a lane.

WHAT IT PINS. The XLU keeps the slots a pop leaves, so the 96 a tile does not read are popped too: left there, the next
tile's pops would take them.

torch equivalent: x * 2.
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

HEADS, ROWS, COLS = 16, 128, 32


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def ops_xlu_transpose_part_of_the_lanes_kernel(x_ptr, o_ptr, HEADS: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
        h, r, c = tl.arange(0, HEADS), tl.arange(0, ROWS), tl.arange(0, COLS)
        at = h[:, None, None] * (ROWS * COLS) + r[None, :, None] * COLS + c[None, None, :]
        x = layout_constraint(tl.load(x_ptr + at) + 1, lane_layout((2, 0, 1)))
        tl.store(o_ptr + at, layout_constraint(x, lane_layout((1, 0, 2))) * 2)

    return ops_xlu_transpose_part_of_the_lanes_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-1000, 1000, (HEADS, ROWS, COLS), generator=g).to(torch.float32)}


def reference(inputs):
    return {"o": (inputs["x"] + 1) * 2}


SPEC = KernelSpec(
    name="ops_xlu_transpose_part_of_the_lanes_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "HEADS": "constexpr", "ROWS": "constexpr", "COLS": "constexpr"},
    constexprs={"HEADS": HEADS, "ROWS": ROWS, "COLS": COLS},
    args=[Arg("x", IN, "float32", (HEADS, ROWS, COLS)), Arg("o", OUT, "float32", (HEADS, ROWS, COLS))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"3-target-specific.mlir": {'rs2 = 1 : i64': 128}},
)
