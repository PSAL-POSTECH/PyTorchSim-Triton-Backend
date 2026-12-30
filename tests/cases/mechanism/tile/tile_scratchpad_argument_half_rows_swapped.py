"""x, 28 rows of 128 in one row of the scratchpad (Arg.memory), with the halves of each row swapped and one negated, as
a rotary embedding reads it: two masked loads, 64 columns past the row and 64 before it. Breaks if the second, which
starts before the tensor and is masked there, is read from the row before."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 28, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_half_rows_swapped(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
        r, c = tl.arange(0, B)[:, None], tl.arange(0, C)[None, :]
        at, low = r * C + c, c < C // 2
        high_half = tl.load(x_ptr + at + C // 2, mask=(r < R) & low, other=0.0)
        low_half = tl.load(x_ptr + at - C // 2, mask=(r < R) & (c >= C // 2), other=0.0)
        tl.store(y_ptr + at, tl.where(low, -high_half, low_half), mask=r < R)

    return tile_scratchpad_argument_half_rows_swapped


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R * C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    y = inputs["x"].reshape(R, C).roll(C // 2, dims=1)
    y[:, :C // 2] *= -1
    return {"y": y.reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_half_rows_swapped", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "B": "constexpr"},
    constexprs={"R": R, "C": C, "B": 32},
    args=[Arg("x", IN, "float32", (R * C,), SCRATCHPAD), Arg("y", OUT, "float32", (R * C,), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 0, "pytorchsim.convert_layout": 2}},
)
