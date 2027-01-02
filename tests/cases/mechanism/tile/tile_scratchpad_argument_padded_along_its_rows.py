"""x, 256 channels of 64 steps each, its channels over the lanes in the scratchpad (Arg.strides), after three zero steps
a channel, as a causal convolution pads it. The block of 128 starts three steps before the channel, and its second half
moves only the last three. Breaks if the elements of a part of an axis are counted from the axis's first."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

C, T, P, B = 256, 64, 3, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_padded_along_its_rows(x_ptr, y_ptr, C: tl.constexpr, T: tl.constexpr,
                                                       P: tl.constexpr, B: tl.constexpr):
        c, t = tl.arange(0, C)[:, None], tl.arange(0, B)[None, :]
        inside = t < T + P
        x = tl.load(x_ptr + (t - P + T * c), mask=(t >= P) & inside, other=0.0)
        tl.store(y_ptr + (t + (T + P) * c), x, mask=inside)

    return tile_scratchpad_argument_padded_along_its_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(C * T, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    return {"y": torch.nn.functional.pad(inputs["x"].reshape(C, T), (P, 0)).reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_padded_along_its_rows", kernel=kernel,
    signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "C": "constexpr", "T": "constexpr", "P": "constexpr",
               "B": "constexpr"},
    constexprs={"C": C, "T": T, "P": P, "B": B},
    args=[Arg("x", IN, "bfloat16", (C * T,), SCRATCHPAD, sizes=(T, C), strides=(1, T)),
          Arg("y", OUT, "bfloat16", (C * (T + P),), SCRATCHPAD, sizes=(T + P, C), strides=(1, T + P))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
