"""x, 28 rows of 128 in the scratchpad (Arg.memory), doubled where it is, and the second half of each row, read before
that store into the lanes of the first, written to y. Breaks if the doubled x is made in the slot: y then holds it."""
from pytorchsim_triton_compiler.contract.kernel_spec import INOUT, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 28, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_half_rows_read_then_stored(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr,
                                                            B: tl.constexpr):
        r, c = tl.arange(0, B)[:, None], tl.arange(0, C)[None, :]
        at = r * C + c
        twice = tl.load(x_ptr + at, mask=r < R, other=0.0) * 2.0
        half = tl.load(x_ptr + at + C // 2, mask=(r < R) & (c < C // 2), other=0.0)
        tl.store(x_ptr + at, twice, mask=r < R)
        tl.store(y_ptr + at, half, mask=r < R)

    return tile_scratchpad_argument_half_rows_read_then_stored


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    y = inputs["x"].roll(C // 2, dims=1)
    y[:, C // 2:] = 0
    return {"x": inputs["x"] * 2.0, "y": y}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_half_rows_read_then_stored", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "B": "constexpr"},
    constexprs={"R": R, "C": C, "B": 32},
    args=[Arg("x", INOUT, "float32", (R, C), SCRATCHPAD), Arg("y", OUT, "float32", (R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
