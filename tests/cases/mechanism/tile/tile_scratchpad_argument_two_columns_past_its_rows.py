"""Two columns of y, 200 rows of 64 in the scratchpad (Arg.memory), stored 128 rows at a time: the second block is
masked to the rows left and ends past the slot. Breaks if a lane past the two columns, or a row past the bound, is
written."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

R, C, N, BR = 200, 64, 2, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_two_columns_past_its_rows(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr,
                                                           N: tl.constexpr, BR: tl.constexpr):
        c = tl.arange(0, N)[None, :]
        for start in range(0, R, BR):
            r = start + tl.arange(0, BR)[:, None]
            x = tl.load(x_ptr + r * N + c, mask=r < R, other=0.0)
            tl.store(y_ptr + r * C + c, x + 1.0, mask=r < R)

    return tile_scratchpad_argument_two_columns_past_its_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, N, generator=g), "y": torch.randn(R, C, generator=g)}


def reference(inputs):
    want = inputs["y"].clone()
    want[:, :N] = inputs["x"] + 1.0
    return {"y": want}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_two_columns_past_its_rows", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "N": "constexpr",
               "BR": "constexpr"},
    constexprs={"R": R, "C": C, "N": N, "BR": BR},
    args=[Arg("x", IN, "float32", (R, N)), Arg("y", INOUT, "float32", (R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
