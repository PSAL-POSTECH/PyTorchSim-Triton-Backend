"""24576 elements in the scratchpad read as 128 blocks of 96 pairs, the pair over two lanes. Breaks if a run of whole
lane rounds that the tile has in another shape is refused."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, W, BH, BW = 128, 96, 64, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_cut_into_pairs(x_ptr, y_ptr,
                                                H: tl.constexpr, W: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
        for b in range(0, H, BH):
            i = b + tl.arange(0, BH)[:, None, None]
            j = tl.arange(0, BW)[None, :, None]
            k = tl.arange(0, 2)[None, None, :]
            tl.store(y_ptr + i * 192 + j * 2 + k, tl.load(x_ptr + i * 192 + j * 2 + k, mask=j < W), mask=j < W)

    return tile_scratchpad_argument_cut_into_pairs


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H * W * 2, generator=g)}


def reference(inputs):
    x = inputs["x"]
    return {"y": x.view(H, W, 2)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_cut_into_pairs", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32",
               "H": "constexpr", "W": "constexpr", "BH": "constexpr", "BW": "constexpr"},
    constexprs={"H": H, "W": W, "BH": BH, "BW": BW},
    args=[Arg("x", IN, "float32", (H * W * 2,), SCRATCHPAD), Arg("y", OUT, "float32", (H, W, 2))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
