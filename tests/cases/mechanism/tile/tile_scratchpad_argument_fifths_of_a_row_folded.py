"""x, a row of 15 in the scratchpad (Arg.memory), whose three runs of 5 are folded into their largest by one tile of 8
read at 0, 5 and 10. Breaks if the bound of 5 goes, since nothing reads past it: the tile at 10 then ends past the row,
and starting off lane 0 it is no view of the slot."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, B = 3, 5, 8


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_fifths_of_a_row_folded(x_ptr, y_ptr, C: tl.constexpr, B: tl.constexpr):
        column = tl.arange(0, B)
        mask = column < C
        first = tl.maximum(tl.load(x_ptr + column, mask), tl.load(x_ptr + (5 + column), mask))
        tl.store(y_ptr + column, tl.maximum(first, tl.load(x_ptr + (10 + column), mask)), mask)

    return tile_scratchpad_argument_fifths_of_a_row_folded


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R * C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"].reshape(R, C).amax(0)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_fifths_of_a_row_folded", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "C": "constexpr", "B": "constexpr"},
    constexprs={"C": C, "B": B},
    args=[Arg("x", IN, "float32", (R * C,), SCRATCHPAD), Arg("y", OUT, "float32", (C,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
