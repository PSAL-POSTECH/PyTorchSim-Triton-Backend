"""x, 32 by 300 with the 300 over the lanes (Arg.memory), in three lane rounds, the last not full, read as 6 by 50 by
32. Breaks if the tile is refused, whose 300 elements a row are no multiple of the lanes but the whole row."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_of_300_columns_read_six_by_fifty(x_ptr, y_ptr):
        z = tl.arange(0, 8)[:, None, None]
        y = tl.arange(0, 64)[None, :, None]
        x = tl.arange(0, 32)[None, None, :]
        v = tl.load(x_ptr + (x + 32 * y + 1600 * z), (y < 50) & (x < 32) & (z < 6), other=0.0)
        tl.store(y_ptr + (x + 32 * y + 1600 * z), v * 2, (y < 50) & (x < 32) & (z < 6))

    return tile_scratchpad_argument_of_300_columns_read_six_by_fifty


def make_inputs(torch, seed=0):
    return {"x": torch.randn(9600, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": (inputs["x"][:9600] * 2).clone()}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_of_300_columns_read_six_by_fifty", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32"}, constexprs={},
    args=[Arg("x", IN, "float32", (9600,), SCRATCHPAD, sizes=(32, 300), strides=(1, 32), assigned=True),
          Arg("y", OUT, "float32", (9600,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
