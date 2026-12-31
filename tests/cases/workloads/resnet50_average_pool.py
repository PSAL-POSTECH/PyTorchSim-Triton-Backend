"""ResNet-50's average pool with the last block's addition and relu fused, as Inductor writes it: the 49 pixels of a
tile of 64 summed for each of 2048 channels, every tensor in the scratchpad (Arg.memory). Breaks if a pixel past the
49th is summed, or read from the slot behind the image's."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, N, B = 49, 2048, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def resnet50_average_pool(r_ptr, o_ptr, x_ptr, M: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
        n, i = tl.arange(0, N)[:, None], tl.arange(0, B)[None, :]
        x = tl.load(x_ptr + (n + N * i), i < M, other=0.0).to(tl.float32)
        r = tl.load(r_ptr + (n + N * i), i < M, other=0.0).to(tl.float32)
        y = tl.broadcast_to(tl.maximum(x + r, 0.0), [N, B])
        tl.store(o_ptr + n, tl.sum(tl.where(i < M, y, 0.0), 1)[:, None] / tl.full([1, 1], 49.0, tl.float32))

    return resnet50_average_pool


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(M, N, generator=g).to(torch.bfloat16) for k in "rx"}


def reference(inputs):
    import torch
    return {"o": torch.relu(inputs["x"].float() + inputs["r"].float()).reshape(M, N).mean(0)}


SPEC = KernelSpec(
    name="resnet50_average_pool", kernel=kernel,
    signature={"r_ptr": "*bf16", "o_ptr": "*fp32", "x_ptr": "*bf16", "M": "constexpr", "N": "constexpr",
               "B": "constexpr"},
    constexprs={"M": M, "N": N, "B": B},
    args=[Arg("r", IN, "bfloat16", (M, N), SCRATCHPAD), Arg("o", OUT, "float32", (N,), SCRATCHPAD),
          Arg("x", IN, "bfloat16", (M, N), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-4,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 0, "pytorchsim.convert_layout": 0}},
)
