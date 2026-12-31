"""x, 12 blocks of 1024 rows in the scratchpad's last slot (Arg.memory), read by tiles of 8 blocks with a pad past
them, which y keeps. Breaks if the last tile is read whole under its mask: the timing run has no memory past the
slot."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, R, C, B = 12, 1024, 128, 8


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_padded_past_its_last_block(x_ptr, y_ptr, H: tl.constexpr, R: tl.constexpr,
                                                            C: tl.constexpr, B: tl.constexpr):
        row, column = tl.arange(0, R)[None, :, None], tl.arange(0, C)[None, None, :]
        for first in range(0, H, B):
            block = first + tl.arange(0, B)[:, None, None]
            x = tl.load(x_ptr + block * R * C + row * C + column, mask=block < H, other=1.0)
            tl.store(y_ptr + block * R * C + row * C + column, -x)

    return tile_scratchpad_argument_padded_past_its_last_block


def make_inputs(torch, seed=0):
    return {"x": torch.randn(H * R, C, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)}


def reference(inputs):
    import torch
    return {"y": -torch.cat((inputs["x"], torch.ones((16 - H) * R, C, dtype=torch.bfloat16)))}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_padded_past_its_last_block", kernel=kernel,
    signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "H": "constexpr", "R": "constexpr", "C": "constexpr",
               "B": "constexpr"},
    constexprs={"H": H, "R": R, "C": C, "B": B},
    args=[Arg("x", IN, "bfloat16", (H * R, C), SCRATCHPAD), Arg("y", OUT, "bfloat16", (16 * R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
