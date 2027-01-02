"""Every second of the 14 columns of 7 rows, 49 elements, of each of 64 blocks of the scratchpad, as a convolution of
stride 2 reads its pixels. Breaks if the 49 are padded to 56 lanes, past the next block's first."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, W, BH, BW = 64, 49, 64, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_every_second_of_short_rows(x_ptr, y_ptr, H: tl.constexpr, W: tl.constexpr,
                                                            BH: tl.constexpr, BW: tl.constexpr):
        i = tl.arange(0, BH)[:, None]
        j = tl.arange(0, BW)[None, :]
        tl.store(y_ptr + i * W + j, tl.load(x_ptr + 2 * j + 98 * i, mask=j < W), mask=j < W)

    return tile_scratchpad_argument_every_second_of_short_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H, 7, 14, generator=g)}


def reference(inputs):
    return {"y": inputs["x"].view(H, W, 2)[..., 0]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_every_second_of_short_rows", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32",
               "H": "constexpr", "W": "constexpr", "BH": "constexpr", "BW": "constexpr"},
    constexprs={"H": H, "W": W, "BH": BH, "BW": BW},
    args=[Arg("x", IN, "float32", (H, 7, 14), SCRATCHPAD, sizes=(1, H, 7, 14), strides=(H * 98, 98, 14, 1),
              assigned=True),
          Arg("y", OUT, "float32", (H, W), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
