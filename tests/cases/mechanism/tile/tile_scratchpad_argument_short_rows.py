"""x, 1024 rows of 4 in the scratchpad (Arg.memory), read with a column z appended to each row into y, 1024 rows of 5
there. Breaks if the slots put the 4 or 5 columns over the lanes and not the rows, whose tile would cross the lanes, or
if the load's masked fifth element is taken for the next row's first."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, C = 1024, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_short_rows(x_ptr, z_ptr, y_ptr, N: tl.constexpr, C: tl.constexpr):
        row, column = tl.arange(0, N)[:, None], tl.arange(0, 2 * C)[None, :]
        x = tl.load(x_ptr + row * C + column, mask=column < C, other=0.0)
        z = tl.load(z_ptr + row)
        tl.store(y_ptr + row * (C + 1) + column, tl.where(column < C, x, z) * 2.0, mask=column < C + 1)

    return tile_scratchpad_argument_short_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(N, C, generator=g), "z": torch.randn(N, generator=g)}


def reference(inputs):
    import torch
    return {"y": torch.cat([inputs["x"], inputs["z"][:, None]], 1) * 2.0}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_short_rows", kernel=kernel,
    signature={"x_ptr": "*fp32", "z_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr", "C": "constexpr"},
    constexprs={"N": N, "C": C},
    args=[Arg("x", IN, "float32", (N, C), SCRATCHPAD), Arg("z", IN, "float32", (N,)),
          Arg("y", OUT, "float32", (N, C + 1), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 1, "pytorchsim.convert_layout": 0}},
)
