"""The result of an image's first convolution, [line, column, piece, channel] with a channel a lane, turned to a line a
lane: [piece, column, channel, line]. Written by hand: an operation of ResNet-50 as XLA compiles it, which PyTorchSim
does not build yet."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def convolution_to_lanes(y_ptr, out_ptr, LINES: tl.constexpr, WIDE: tl.constexpr):
        """WIDE columns of every piece."""
        line = tl.arange(0, 128)[None, None, None, :]
        w = tl.program_id(0) * WIDE + tl.arange(0, WIDE)[None, :, None, None]
        piece, channel = tl.arange(0, 8)[:, None, None, None], tl.arange(0, 64)[None, None, :, None]
        y = tl.load(y_ptr + ((line * 16 + w) * 8 + piece) * 64 + channel, mask=line < LINES)
        y = layout_constraint(y, lane_layout([3, 2, 1, 0]))
        tl.store(out_ptr + ((piece * 16 + w) * 64 + channel) * 128 + line, y, mask=line < LINES)

    return convolution_to_lanes


def make_inputs(torch, seed=0):
    return {"y": torch.randn(112, 16, 8, 64, generator=torch.Generator().manual_seed(seed)).bfloat16()}


def reference(inputs):
    import torch
    out = torch.zeros(8, 16, 64, 128, dtype=torch.bfloat16)
    out[..., :112] = inputs["y"].permute(2, 1, 3, 0)
    return {"out": out}


SPEC = KernelSpec(
    name="convolution_to_lanes", kernel=kernel,
    signature={"y_ptr": "*bf16", "out_ptr": "*bf16", "LINES": "constexpr", "WIDE": "constexpr"},
    constexprs={"LINES": 112, "WIDE": 4},
    args=[Arg("y", IN, "bfloat16", (112, 16, 8, 64), SCRATCHPAD, assigned=True),
          Arg("out", OUT, "bfloat16", (8, 16, 64, 128), SCRATCHPAD, assigned=True)],
    grid=(4, 1, 1), parallel_axes=("z", "y", "x"), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
