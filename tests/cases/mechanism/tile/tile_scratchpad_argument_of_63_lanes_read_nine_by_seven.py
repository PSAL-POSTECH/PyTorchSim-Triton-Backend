"""x, 16 rows of 63 in the scratchpad (Arg.memory), each read as 9 by 7 by a tile padded to 16 by 8. Breaks if the
bound of 7 goes, since nothing reads past it: the 8 elements then lie in the lanes of the next 7."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_of_63_lanes_read_nine_by_seven(x_ptr, y_ptr):
        z = tl.arange(0, 16)[:, None, None]
        y = tl.arange(0, 8)[None, :, None]
        x = tl.arange(0, 16)[None, None, :]
        v = tl.load(x_ptr + (x * 63 + y + 7 * z), (y < 7) & (x < 16) & (z < 9), other=0.0)
        tl.store(y_ptr + (x + 16 * y + 112 * z), v * 2, (y < 7) & (x < 16) & (z < 9))

    return tile_scratchpad_argument_of_63_lanes_read_nine_by_seven


def make_inputs(torch, seed=0):
    return {"x": torch.randn(1008, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": (inputs["x"].view(16, 9, 7).permute(1, 2, 0).reshape(-1)[:1008] * 2).clone()}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_of_63_lanes_read_nine_by_seven", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32"}, constexprs={},
    args=[Arg("x", IN, "float32", (1008,), SCRATCHPAD, sizes=(16, 63), strides=(63, 1), assigned=True),
          Arg("y", OUT, "float32", (1008,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
