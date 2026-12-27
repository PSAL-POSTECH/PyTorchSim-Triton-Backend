"""x, rows of 1024 columns in DRAM, copied into the scratchpad argument y a block of rows at a time, as the frontend's
program copy loads a weight. Breaks if a tile gets a buffer of its own instead of the DMA landing in y's slot, or the
DMA's scratchpad address leaves out where the view of the slot starts."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, ROWS, COLUMNS = 96, 1024, 32, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_loaded_by_dma(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, ROWS: tl.constexpr,
                                               COLUMNS: tl.constexpr):
        c = tl.arange(0, COLUMNS)[None, :]
        for start in range(0, R, ROWS):
            at = (start + tl.arange(0, ROWS)[:, None]) * C + c
            tl.store(y_ptr + at, tl.load(x_ptr + at, mask=c < C), mask=c < C)

    return tile_scratchpad_argument_loaded_by_dma


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_loaded_by_dma", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "ROWS": "constexpr",
               "COLUMNS": "constexpr"},
    constexprs={"R": R, "C": C, "ROWS": ROWS, "COLUMNS": COLUMNS},
    args=[Arg("x", IN, "float32", (R, C)), Arg("y", OUT, "float32", (R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {
        "pytorchsim.transfer": 1, "affine.vector_store": 0}},
)
