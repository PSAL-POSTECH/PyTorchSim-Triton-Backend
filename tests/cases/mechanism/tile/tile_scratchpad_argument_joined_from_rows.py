"""32 rows of 10 elements in the scratchpad read as one of 320, the lanes of which hold elements of other lanes. Breaks
if a tile whose lane axis goes through the rows of its slot is refused."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, W, BH, BW = 32, 10, 32, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_joined_from_rows(x_ptr, y_ptr, H: tl.constexpr, W: tl.constexpr,
                                                  BH: tl.constexpr, BW: tl.constexpr):
        j = tl.arange(0, BW)[None, :]
        tl.store(y_ptr + j, tl.load(x_ptr + j, mask=j < H * W), mask=j < H * W)

    return tile_scratchpad_argument_joined_from_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H, W, generator=g)}


def reference(inputs):
    return {"y": inputs["x"].view(H * W)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_joined_from_rows", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "H": "constexpr", "W": "constexpr", "BH": "constexpr",
               "BW": "constexpr"},
    constexprs={"H": H, "W": W, "BH": BH, "BW": BW},
    args=[Arg("x", IN, "float32", (H, W), SCRATCHPAD, sizes=(H, W), strides=(W, 1), assigned=True),
          Arg("y", OUT, "float32", (H * W,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
