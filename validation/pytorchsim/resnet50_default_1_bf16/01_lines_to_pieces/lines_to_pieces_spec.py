"""The image of image_to_lanes, [colour, half of the lines, column, line] with a line a lane, cut in 8 pieces of 32
columns with a piece a lane: [line, column, colour, piece]. Written by hand: an operation of ResNet-50 as XLA compiles
it, which PyTorchSim does not build yet."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def lines_to_pieces(x_ptr, out_ptr, WIDE: tl.constexpr):
        """128 lines and WIDE columns of every piece."""
        first, half = tl.program_id(0) * WIDE, tl.program_id(1)
        line, w = tl.arange(0, 128)[None, None, None, :], first + tl.arange(0, WIDE)[:, None, None, None]
        colour, piece = tl.arange(0, 4)[None, :, None, None], tl.arange(0, 8)[None, None, :, None]
        x = tl.load(x_ptr + ((colour * 2 + half) * 256 + piece * 32 + w) * 128 + line)
        x = layout_constraint(x, lane_layout([3, 2, 1, 0]))
        tl.store(out_ptr + (((half * 128 + line) * 32 + w) * 4 + colour) * 128 + piece, x)

    return lines_to_pieces


def make_inputs(torch, seed=0):
    return {"x": torch.randn(4, 2, 256, 128, generator=torch.Generator().manual_seed(seed)).bfloat16()}


def reference(inputs):
    import torch
    out = torch.zeros(256, 32, 4, 128, dtype=torch.bfloat16)
    out[..., :8] = inputs["x"].reshape(4, 2, 8, 32, 128).permute(1, 4, 3, 0, 2).reshape(256, 32, 4, 8)
    return {"out": out}


SPEC = KernelSpec(
    name="lines_to_pieces", kernel=kernel,
    signature={"x_ptr": "*bf16", "out_ptr": "*bf16", "WIDE": "constexpr"}, constexprs={"WIDE": 8},
    args=[Arg("x", IN, "bfloat16", (4, 2, 256, 128), SCRATCHPAD, assigned=True),
          Arg("out", OUT, "bfloat16", (256, 32, 4, 128), SCRATCHPAD, assigned=True)],
    grid=(4, 2, 1), parallel_axes=("z", "y", "x"), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
