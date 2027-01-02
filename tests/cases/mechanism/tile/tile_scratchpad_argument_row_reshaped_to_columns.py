"""16 elements over the lanes in the scratchpad written as 4 rows of 4, the 4 over the lanes, in another slot. Breaks if
the store still looks for the layout conversion that the load took over."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, W = 4, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_row_reshaped_to_columns(x_ptr, y_ptr, H: tl.constexpr, W: tl.constexpr):
        i = tl.arange(0, H)[:, None]
        j = tl.arange(0, W)[None, :]
        tl.store(y_ptr + (j + W * i), tl.load(x_ptr + (j + W * i)))

    return tile_scratchpad_argument_row_reshaped_to_columns


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H * W, generator=g)}


def reference(inputs):
    return {"y": inputs["x"].clone()}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_row_reshaped_to_columns", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "H": "constexpr", "W": "constexpr"},
    constexprs={"H": H, "W": W},
    args=[Arg("x", IN, "float32", (H * W,), SCRATCHPAD, sizes=(1, 1, H * W), strides=(H * W, H * W, 1)),
          Arg("y", OUT, "float32", (H * W,), SCRATCHPAD, sizes=(H, W), strides=(W, 1), assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
