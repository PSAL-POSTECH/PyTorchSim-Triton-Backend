"""Two images of 4 x 12 pixels of 64 channels, in the scratchpad as one row, read in tiles of 16 pixels with the last 4
masked. The second image's last line puts those 4 past the slot. Breaks if their mask goes because the first image's
may."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

I, H, W, C, B = 2, 4, 12, 64, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_past_a_slot_of_one_row(x_ptr, y_ptr, I: tl.constexpr, H: tl.constexpr,
                                                        W: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
        i = tl.arange(0, I)[:, None, None, None]
        h = tl.arange(0, H)[None, :, None, None]
        w = tl.arange(0, B)[None, None, :, None]
        c = tl.arange(0, C)[None, None, None, :]
        at = ((i * H + h) * W + w) * C + c
        x = tl.load(x_ptr + at, mask=w < W).to(tl.float32)
        tl.store(y_ptr + at, tl.maximum(x * 2.0, 0.0).to(tl.bfloat16), mask=w < W)

    return tile_scratchpad_argument_past_a_slot_of_one_row


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(I * H * W * C, generator=g).bfloat16()}


def reference(inputs):
    return {"y": (inputs["x"] * 2).relu().reshape(I, H, W, C)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_past_a_slot_of_one_row", kernel=kernel,
    signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "I": "constexpr", "H": "constexpr", "W": "constexpr",
               "C": "constexpr", "B": "constexpr"},
    constexprs={"I": I, "H": H, "W": W, "C": C, "B": B},
    args=[Arg("x", IN, "bfloat16", (I * H * W * C,), SCRATCHPAD),
          Arg("y", OUT, "bfloat16", (I, H, W, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
