"""x, 100 rows of 1024 columns in DRAM, copied into the scratchpad argument y 32 rows at a time, the last time 4, as
the frontend's copy loads a weight. Breaks if the mask of the last rows, known only where the loop's last iteration
stands by itself, gives a tile a buffer of its own: a DMA fills a tile whose end only the run knows past that end."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, ROWS, COLUMNS = 100, 1024, 32, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_loaded_in_pieces(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, ROWS: tl.constexpr,
                                                  COLUMNS: tl.constexpr):
        c = tl.arange(0, COLUMNS)[None, :]
        for start in range(0, R, ROWS):
            r = start + tl.arange(0, ROWS)[:, None]
            live = (r < R) & (c < C)
            tl.store(y_ptr + r * C + c, tl.load(x_ptr + r * C + c, mask=live), mask=live)

    return tile_scratchpad_argument_loaded_in_pieces


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_loaded_in_pieces", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "ROWS": "constexpr",
               "COLUMNS": "constexpr"},
    constexprs={"R": R, "C": C, "ROWS": ROWS, "COLUMNS": COLUMNS},
    args=[Arg("x", IN, "float32", (R, C)), Arg("y", OUT, "float32", (R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {
        "pytorchsim.transfer": 2, "memref.alloc": 0, "affine.vector_store": 0}},
)
