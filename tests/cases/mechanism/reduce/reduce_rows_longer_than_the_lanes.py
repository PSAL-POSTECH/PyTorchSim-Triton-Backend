"""A row max and a row sum of a tile of 4 rows of 1024, its columns on the 128 lanes eight laps deep.

WHAT IT PINS. Each lane folds its eight laps of the four rows from one load of the 32 elements, in halves (16, 8, 4),
before the cross-lane fold: no loop over the laps; each row's result is unchanged.

WHAT WOULD BREAK IT. A loop that loads a lap of four at a time and combines it into a carried vector, eight trips of
a load, a combine, two increments and a branch.

torch equivalent: x.amax(1), y.sum(1).
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, C = 4, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_rows_longer_than_the_lanes_kernel(x_ptr, y_ptr, ox_ptr, oy_ptr, R: tl.constexpr, C: tl.constexpr):
        rr, rc = tl.arange(0, R), tl.arange(0, C)
        x = tl.load(x_ptr + rr[:, None] * C + rc[None, :])
        y = tl.load(y_ptr + rr[:, None] * C + rc[None, :])
        tl.store(ox_ptr + rr, tl.max(x, axis=1))
        tl.store(oy_ptr + rr, tl.sum(y, axis=1))

    return reduce_rows_longer_than_the_lanes_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, C, generator=g), "y": torch.randn(R, C, generator=g)}


def reference(inputs):
    return {"ox": inputs["x"].amax(1), "oy": inputs["y"].sum(1)}


SPEC = KernelSpec(
    name="reduce_rows_longer_than_the_lanes_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "ox_ptr": "*fp32", "oy_ptr": "*fp32", "R": "constexpr",
               "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (R, C)), Arg("y", IN, "float32", (R, C)),
          Arg("ox", OUT, "float32", (R,)), Arg("oy", OUT, "float32", (R,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
    expect_ir={"08-transformed.mlir": {"vector.extract_strided_slice": 12}},
)
