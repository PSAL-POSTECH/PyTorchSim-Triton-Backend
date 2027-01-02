"""24 rows of 1024 numbers in the scratchpad (Arg.memory), read 8 rows by 256 columns at a time, 200 columns apart: a tile
starts at any eighth lane, lies in up to three lane rounds, and the last is masked past the row's end. Breaks if an element
is taken from another lane, round or row."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, BR, BC, STEP = 24, 1024, 8, 256, 200


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_from_any_lane(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, BR: tl.constexpr,
                                                    BC: tl.constexpr, STEP: tl.constexpr):
        for c0 in range(0, C, STEP):
            c = c0 + tl.arange(0, BC)[None, :]
            inside = (c < C) & (c < c0 + STEP)
            for r0 in range(0, R, BR):
                at = (r0 + tl.arange(0, BR)[:, None]) * C + c
                tl.store(y_ptr + at, tl.load(x_ptr + at, mask=inside, other=0.0) * 2, mask=inside)

    return tile_scratchpad_argument_rows_from_any_lane


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"] * 2}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_from_any_lane", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "BR": "constexpr",
               "BC": "constexpr", "STEP": "constexpr"},
    constexprs={"R": R, "C": C, "BR": BR, "BC": BC, "STEP": STEP},
    args=[Arg("x", IN, "float32", (R, C), SCRATCHPAD), Arg("y", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
