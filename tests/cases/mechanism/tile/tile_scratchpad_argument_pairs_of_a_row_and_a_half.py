"""576 elements over the lanes in the scratchpad written as 288 rows of 2, the 2 over the lanes, as a reshape kernel does.
Breaks if the last half lane round, which fills a part of the tile's lanes, is refused."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, W, BH = 288, 2, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_pairs_of_a_row_and_a_half(x_ptr, y_ptr, H: tl.constexpr, W: tl.constexpr,
                                                           BH: tl.constexpr):
        i = tl.arange(0, BH)[:, None]
        j = tl.arange(0, W)[None, :]
        tl.store(y_ptr + (j + W * i), tl.load(x_ptr + (j + W * i), i < H).to(tl.float32), i < H)

    return tile_scratchpad_argument_pairs_of_a_row_and_a_half


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H * W, generator=g).bfloat16()}


def reference(inputs):
    return {"y": inputs["x"].clone()}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_pairs_of_a_row_and_a_half", kernel=kernel,
    signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "H": "constexpr", "W": "constexpr", "BH": "constexpr"},
    constexprs={"H": H, "W": W, "BH": BH},
    args=[Arg("x", IN, "bfloat16", (H * W,), SCRATCHPAD, sizes=(1, H * W), strides=(H * W, 1)),
          Arg("y", OUT, "bfloat16", (H * W,), SCRATCHPAD, sizes=(H, W), strides=(W, 1), assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
