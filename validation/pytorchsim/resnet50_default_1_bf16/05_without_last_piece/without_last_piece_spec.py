"""The 112 columns of an image out of its 8 pieces of 16, [column, channel, line] with a line a lane: a copy of all but
the last piece, which lies behind the image. Written by hand: an operation of ResNet-50 as XLA compiles it, which
PyTorchSim does not build yet."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def without_last_piece(y_ptr, out_ptr, WIDE: tl.constexpr):
        """WIDE columns."""
        w, channel = tl.program_id(0) * WIDE + tl.arange(0, WIDE)[:, None, None], tl.arange(0, 64)[None, :, None]
        at = (w * 64 + channel) * 128 + tl.arange(0, 128)[None, None, :]
        tl.store(out_ptr + at, tl.load(y_ptr + at))

    return without_last_piece


def make_inputs(torch, seed=0):
    return {"y": torch.randn(128, 64, 128, generator=torch.Generator().manual_seed(seed)).bfloat16()}


def reference(inputs):
    return {"out": inputs["y"][:112].contiguous()}


SPEC = KernelSpec(
    name="without_last_piece", kernel=kernel,
    signature={"y_ptr": "*bf16", "out_ptr": "*bf16", "WIDE": "constexpr"}, constexprs={"WIDE": 8},
    args=[Arg("y", IN, "bfloat16", (128, 64, 128), SCRATCHPAD, assigned=True),
          Arg("out", OUT, "bfloat16", (112, 64, 128), SCRATCHPAD, assigned=True)],
    grid=(14, 1, 1), parallel_axes=("z", "y", "x"), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
