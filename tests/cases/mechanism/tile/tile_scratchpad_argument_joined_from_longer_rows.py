"""32 rows of 40 elements in the scratchpad read as one of 1280, of which row 16 starts at lane 0 again, in the sixth lane
round of the tile. Breaks if that row is put at a round counted in elements."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, W, BH, BW = 32, 40, 32, 2048


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_joined_from_longer_rows(x_ptr, y_ptr, H: tl.constexpr, W: tl.constexpr,
                                                         BH: tl.constexpr, BW: tl.constexpr):
        j = tl.arange(0, BW)[None, :]
        tl.store(y_ptr + j, tl.load(x_ptr + j, mask=j < H * W), mask=j < H * W)

    return tile_scratchpad_argument_joined_from_longer_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H, W, generator=g)}


def reference(inputs):
    return {"y": inputs["x"].view(H * W)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_joined_from_longer_rows", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "H": "constexpr", "W": "constexpr", "BH": "constexpr",
               "BW": "constexpr"},
    constexprs={"H": H, "W": W, "BH": BH, "BW": BW},
    args=[Arg("x", IN, "float32", (H, W), SCRATCHPAD, sizes=(H, W), strides=(W, 1), assigned=True),
          Arg("y", OUT, "float32", (H * W,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
