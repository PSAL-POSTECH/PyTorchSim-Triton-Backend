"""320 elements in the scratchpad read as 32 rows of 10, which start in 32 lanes. Breaks if a row that starts off lane 0
or goes on in the next lane round is refused."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, W, BH, BW = 32, 10, 32, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_cut_into_rows(x_ptr, y_ptr, H: tl.constexpr, W: tl.constexpr,
                                               BH: tl.constexpr, BW: tl.constexpr):
        for b in range(0, H, BH):
            i = b + tl.arange(0, BH)[:, None]
            j = tl.arange(0, BW)[None, :]
            inside = (i < H) & (j < W)
            tl.store(y_ptr + i * W + j, tl.load(x_ptr + i * W + j, mask=inside), mask=inside)

    return tile_scratchpad_argument_cut_into_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H * W, generator=g)}


def reference(inputs):
    return {"y": inputs["x"].view(H, W)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_cut_into_rows", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "H": "constexpr", "W": "constexpr", "BH": "constexpr",
               "BW": "constexpr"},
    constexprs={"H": H, "W": W, "BH": BH, "BW": BW},
    args=[Arg("x", IN, "float32", (H * W,), SCRATCHPAD),
          Arg("y", OUT, "float32", (H, W))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
