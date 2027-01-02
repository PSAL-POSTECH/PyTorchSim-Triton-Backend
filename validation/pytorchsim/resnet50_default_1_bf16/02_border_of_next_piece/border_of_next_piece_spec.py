"""Beside each piece of an image cut in 8, [line, column, colour, piece] with a piece a lane, the first 6 columns of the
next piece, which the convolution's windows at its end reach into: a move by one lane. Written by hand: an operation of
ResNet-50 as XLA compiles it, which PyTorchSim does not build yet."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def border_of_next_piece(x_ptr, out_ptr, LINES: tl.constexpr):
        h, colour = tl.arange(0, 32)[:, None, None, None], tl.arange(0, 4)[None, None, :, None]
        piece = tl.arange(0, 128)[None, None, None, :]
        for first in tl.static_range(0, LINES, 32):
            for part in tl.static_range(0, 2):
                w = 4 * part + tl.arange(0, 4 >> part)[None, :, None, None]
                x = tl.load(x_ptr + (((first + h) * 32 + w) * 4 + colour) * 128 + piece)
                x = tl.gather(x, tl.broadcast_to((piece + 1) % 128, (32, 4 >> part, 4, 128)), 3)
                tl.store(out_ptr + (((first + h) * 8 + w) * 4 + colour) * 128 + piece, x)

    return border_of_next_piece


def make_inputs(torch, seed=0):
    return {"x": torch.randn(256, 32, 4, 128, generator=torch.Generator().manual_seed(seed)).bfloat16()}


def reference(inputs):
    import torch
    out = torch.zeros(224, 8, 4, 128, dtype=torch.bfloat16)
    out[:, :6] = inputs["x"][:224, :6].roll(-1, 3)
    return {"out": out}


SPEC = KernelSpec(
    name="border_of_next_piece", kernel=kernel,
    signature={"x_ptr": "*bf16", "out_ptr": "*bf16", "LINES": "constexpr"}, constexprs={"LINES": 224},
    args=[Arg("x", IN, "bfloat16", (256, 32, 4, 128), SCRATCHPAD, assigned=True),
          Arg("out", OUT, "bfloat16", (224, 8, 4, 128), SCRATCHPAD, assigned=True)],
    grid=(1, 1, 1), parallel_axes=("z", "y", "x"), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
