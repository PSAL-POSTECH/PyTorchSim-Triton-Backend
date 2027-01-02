"""The first 448 of a slot's 512 columns written to a slot with the columns over the lanes, 3 and a half lane rounds of
them, as a slice of a concatenation is. Breaks if a part of a lane round crosses an element at a time: the kernel then
holds millions of instructions and does not finish compiling."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

ROWS, PITCH, COLS = 4096, 512, 448


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_columns_transposed(x_ptr, o_ptr, ROWS: tl.constexpr, PITCH: tl.constexpr,
                                                    COLS: tl.constexpr):
        r, c = tl.arange(0, ROWS)[:, None], tl.arange(0, PITCH)[None, :]
        tl.store(o_ptr + r * COLS + c, tl.load(x_ptr + r * PITCH + c, mask=c < COLS), mask=c < COLS)

    return tile_scratchpad_argument_columns_transposed


def make_inputs(torch, seed=0):
    return {"x": torch.randn(ROWS, PITCH, generator=torch.Generator().manual_seed(seed)).bfloat16()}


def reference(inputs):
    return {"o": inputs["x"][:, :COLS].contiguous()}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_columns_transposed", kernel=kernel,
    signature={"x_ptr": "*bf16", "o_ptr": "*bf16", "ROWS": "constexpr", "PITCH": "constexpr", "COLS": "constexpr"},
    constexprs={"ROWS": ROWS, "PITCH": PITCH, "COLS": COLS},
    args=[Arg("x", IN, "bfloat16", (ROWS, PITCH), SCRATCHPAD, sizes=(PITCH, ROWS), strides=(1, PITCH), assigned=True),
          Arg("o", OUT, "bfloat16", (ROWS, COLS), SCRATCHPAD, sizes=(ROWS, COLS), strides=(COLS, 1), assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
