"""Every second element of each of 40 rows of 128 in the scratchpad, one row of their product, from the first and from the next on, as the
halves of a rotary embedding are read. Breaks if a tile whose lanes hold elements a step apart is refused."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, W, BH = 40, 64, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_every_second_of_a_row(x_ptr, y_ptr, z_ptr,
                                                       H: tl.constexpr, W: tl.constexpr, BH: tl.constexpr):
        i = tl.arange(0, BH)[:, None]
        j = tl.arange(0, W)[None, :]
        inside = i < H
        tl.store(y_ptr + i * W + j, tl.load(x_ptr + 2 * j + 128 * i, mask=inside), mask=inside)
        tl.store(z_ptr + i * W + j, tl.load(x_ptr + 1 + 2 * j + 128 * i, mask=inside), mask=inside)

    return tile_scratchpad_argument_every_second_of_a_row


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H * 128, generator=g)}


def reference(inputs):
    x = inputs["x"]
    return {"y": x.view(H, W, 2)[..., 0], "z": x.view(H, W, 2)[..., 1]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_every_second_of_a_row", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "z_ptr": "*fp32",
               "H": "constexpr", "W": "constexpr", "BH": "constexpr"},
    constexprs={"H": H, "W": W, "BH": BH},
    args=[Arg("x", IN, "float32", (H * 128,), SCRATCHPAD), Arg("y", OUT, "float32", (H, W)),
          Arg("z", OUT, "float32", (H, W))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
