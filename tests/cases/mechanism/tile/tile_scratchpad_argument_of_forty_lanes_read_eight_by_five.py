"""x, 128 by 40 with the 40 over the lanes (Arg.memory), read as 8 by 5 by 128 by a tile whose lanes walk the 5,
padded to 8. Breaks if the bound of 5 goes, since nothing reads past it: the 8 elements then lie in the lanes of the
next 5."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_of_forty_lanes_read_eight_by_five(x_ptr, y_ptr):
        z = tl.arange(0, 8)[:, None, None]
        y = tl.arange(0, 8)[None, :, None]
        x = tl.arange(0, 128)[None, None, :]
        v = tl.load(x_ptr + (x + 128 * y + 640 * z), (y < 5) & (x < 128) & (z < 8), other=0.0)
        tl.store(y_ptr + (x + 128 * y + 640 * z), v * 2, (y < 5) & (x < 128) & (z < 8))

    return tile_scratchpad_argument_of_forty_lanes_read_eight_by_five


def make_inputs(torch, seed=0):
    return {"x": torch.randn(5120, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": (inputs["x"][:5120] * 2).clone()}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_of_forty_lanes_read_eight_by_five", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32"}, constexprs={},
    args=[Arg("x", IN, "float32", (5120,), SCRATCHPAD, sizes=(128, 40), strides=(1, 128), assigned=True),
          Arg("y", OUT, "float32", (5120,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
