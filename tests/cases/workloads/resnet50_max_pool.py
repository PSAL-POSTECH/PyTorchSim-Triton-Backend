"""ResNet-50's max pool, 3 x 3 with stride 2, from one tensor in the scratchpad (Arg.memory) to another: nine tiles of
every second pixel of every second row, those outside the image masked to -inf. Breaks if a tap's first row or column,
before the slot, is read, or if the 14 rows and columns of a tile of 16 are written past."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

C, H, IH, B = 64, 14, 28, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def resnet50_max_pool(x_ptr, o_ptr, C: tl.constexpr, H: tl.constexpr, IH: tl.constexpr, B: tl.constexpr):
        at, c = tl.arange(0, B), tl.arange(0, C)
        most = tl.full((B, B, C), float("-inf"), tl.bfloat16)
        for i in tl.static_range(3):
            for j in tl.static_range(3):
                h, w = at * 2 + i - 1, at * 2 + j - 1
                most = tl.maximum(most, tl.load(
                    x_ptr + (h[:, None, None] * IH + w[None, :, None]) * C + c[None, None, :],
                    mask=((h >= 0) & (h < IH))[:, None, None] & ((w >= 0) & (w < IH))[None, :, None],
                    other=float("-inf")), tl.PropagateNan.ALL)
        tl.store(o_ptr + (at[:, None, None] * H + at[None, :, None]) * C + c[None, None, :], most,
                 mask=((at < H)[:, None] & (at < H)[None, :])[:, :, None])

    return resnet50_max_pool


def make_inputs(torch, seed=0):
    return {"x": torch.randn(IH, IH, C, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)}


def reference(inputs):
    import torch
    x = inputs["x"].float().reshape(1, IH, IH, C).permute(0, 3, 1, 2)
    return {"o": torch.max_pool2d(x, 3, 2, 1)[0].permute(1, 2, 0).to(torch.bfloat16)}


SPEC = KernelSpec(
    name="resnet50_max_pool", kernel=kernel,
    signature={"x_ptr": "*bf16", "o_ptr": "*bf16", **{k: "constexpr" for k in ("C", "H", "IH", "B")}},
    constexprs={"C": C, "H": H, "IH": IH, "B": B},
    args=[Arg("x", IN, "bfloat16", (IH, IH, C), SCRATCHPAD), Arg("o", OUT, "bfloat16", (H, H, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 0, "pytorchsim.convert_layout": 0}},
)
