"""The result of an image's max pool, [column, channel, line] with a line a lane, turned to a channel a lane and its 56
columns cut in 8 pieces of 7: [line, column, piece, channel]. Written by hand: an operation of ResNet-50 as XLA compiles
it, which PyTorchSim does not build yet."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def pool_to_channels(y_ptr, out_ptr, LINES: tl.constexpr, COLUMNS: tl.constexpr):
        """Four of a piece's COLUMNS columns, or what is left of them."""
        h, w = tl.arange(0, 64)[:, None, None, None], tl.program_id(0) * 4 + tl.arange(0, 4)[None, :, None, None]
        piece, channel = tl.arange(0, 8)[None, None, :, None], tl.arange(0, 64)[None, None, None, :]
        live = (h < LINES) & (w < COLUMNS)
        y = tl.load(y_ptr + ((piece * COLUMNS + w) * 64 + channel) * 128 + h, mask=live)
        y = layout_constraint(y, lane_layout([3, 2, 1, 0]))
        tl.store(out_ptr + ((h * COLUMNS + w) * 8 + piece) * 64 + channel, y, mask=live)

    return pool_to_channels


def make_inputs(torch, seed=0):
    return {"y": torch.randn(56, 64, 128, generator=torch.Generator().manual_seed(seed)).bfloat16()}


def reference(inputs):
    return {"out": inputs["y"][..., :56].reshape(8, 7, 64, 56).permute(3, 1, 0, 2).contiguous()}


SPEC = KernelSpec(
    name="pool_to_channels", kernel=kernel,
    signature={"y_ptr": "*bf16", "out_ptr": "*bf16", "LINES": "constexpr", "COLUMNS": "constexpr"},
    constexprs={"LINES": 56, "COLUMNS": 7},
    args=[Arg("y", IN, "bfloat16", (56, 64, 128), SCRATCHPAD, assigned=True),
          Arg("out", OUT, "bfloat16", (56, 7, 8, 64), SCRATCHPAD, assigned=True)],
    grid=(2, 1, 1), parallel_axes=("z", "y", "x"), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
