"""16 parts of 64 rows by 80 columns laid side by side in the rows of a tensor 1280 wide, both in the scratchpad
(Arg.memory): part h starts at column 80 h, in lane 0, 80, 32, 112, 64, 16, 96 or 48, and runs past the last lane from
four of them. Breaks if the parts are taken to start at lane 0, or where one goes on in the next lane round."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

L, H, D = 64, 16, 80


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_stored_side_by_side(x_ptr, y_ptr, L: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                                                     P: tl.constexpr):
        t = tl.arange(0, L)[:, None, None]
        h = tl.arange(0, H)[None, :, None]
        d = tl.arange(0, P)[None, None, :]
        x = tl.load(x_ptr + h * (L * D) + t * D + d, mask=d < D, other=0.0)
        tl.store(y_ptr + t * (H * D) + h * D + d, x, mask=d < D)

    return tile_scratchpad_argument_stored_side_by_side


def make_inputs(torch, seed=0):
    return {"x": torch.randn(H * L * D, generator=torch.Generator().manual_seed(seed)).bfloat16()}


def reference(inputs):
    return {"y": inputs["x"].reshape(H, L, D).transpose(0, 1).reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_stored_side_by_side", kernel=kernel,
    signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "L": "constexpr", "H": "constexpr", "D": "constexpr",
               "P": "constexpr"},
    constexprs={"L": L, "H": H, "D": D, "P": 128},
    args=[Arg("x", IN, "bfloat16", (H * L * D,), SCRATCHPAD, (H, L, D), (L * D, D, 1)),
          Arg("y", OUT, "bfloat16", (L * H * D,), SCRATCHPAD, (L, H * D), (H * D, 1))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
