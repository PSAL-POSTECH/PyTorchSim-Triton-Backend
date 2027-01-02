"""4 rows of 256 in the scratchpad joined after 160 columns of another tensor, 64 columns a program: a program starts
its load before the tensor, and half of one such tile lies in it. Breaks if a lane reads outside the slot, or if the
elements from the tensor's first on are taken from the row before it."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, W, B = 4, 256, 160, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_joined_from_before_it_across_rounds(x_ptr, y_ptr, o_ptr, R: tl.constexpr, C: tl.constexpr, W: tl.constexpr, B: tl.constexpr):
        c = (tl.program_id(0) * B + tl.arange(0, B))[None, :]
        r = tl.arange(0, R)[:, None]
        x = tl.load(x_ptr + r * W + c, mask=c < W, other=0.0)
        y = tl.load(y_ptr + r * C + c - W, mask=(c >= W) & (c < W + C), other=0.0)
        tl.store(o_ptr + r * (W + C) + c, tl.where(c < W, x, y), mask=c < W + C)

    return tile_scratchpad_argument_joined_from_before_it_across_rounds


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R * W, generator=g), "y": torch.randn(R * C, generator=g)}


def reference(inputs):
    import torch
    return {"o": torch.cat([inputs["x"].view(R, W), inputs["y"].view(R, C)], 1).reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_joined_from_before_it_across_rounds", kernel=kernel,
    signature={**dict.fromkeys(("x_ptr", "y_ptr", "o_ptr"), "*fp32"),
               **dict.fromkeys(("R", "C", "W", "B"), "constexpr")},
    constexprs={"R": R, "C": C, "W": W, "B": B},
    args=[Arg("x", IN, "float32", (R, W)), Arg("y", IN, "float32", (R, C), SCRATCHPAD),
          Arg("o", OUT, "float32", (R, W + C))],
    grid=((W + C + B - 1) // B,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
