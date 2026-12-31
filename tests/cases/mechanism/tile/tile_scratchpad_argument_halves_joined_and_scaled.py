"""lo and hi, R x C rows of 64 bf16 each in the scratchpad (Arg.memory), H lanes and B of C a tile, joined over the
lanes and scaled by s, as a rotary embedding joins its halves. Breaks if either half is copied to a buffer before it is
read, or a lane's 16-bit elements are selected half a register at a time."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, R, C, B = 64, 16, 64, 32


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_halves_joined_and_scaled(
            lo_ptr, hi_ptr, s_ptr, y_ptr, H: tl.constexpr, R: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
        h = tl.arange(0, 2 * H)[:, None, None]
        r = tl.arange(0, R)[None, :, None]
        for c0 in range(0, C, B):
            c = c0 + tl.arange(0, B)[None, None, :]
            low, high = h < H, h >= H
            a = tl.load(lo_ptr + h + (r * C + c) * H, mask=low, other=0.0)
            b = tl.load(hi_ptr + h - H + (r * C + c) * H, mask=high, other=0.0)
            s = tl.load(s_ptr + h + c * (2 * H)).to(tl.float32)
            y = tl.where(low, a, b).to(tl.float32) * s
            tl.store(y_ptr + h + (r * C + c) * (2 * H), y.to(tl.bfloat16))

    return tile_scratchpad_argument_halves_joined_and_scaled


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"lo": torch.randn(R, C, H, generator=g).bfloat16(), "hi": torch.randn(R, C, H, generator=g).bfloat16(),
            "s": torch.randn(C, 2 * H, generator=g).bfloat16()}


def reference(inputs):
    import torch
    x = torch.cat([inputs["lo"], inputs["hi"]], dim=2).float()
    return {"y": (x * inputs["s"].float()).bfloat16()}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_halves_joined_and_scaled", kernel=kernel,
    signature={"lo_ptr": "*bf16", "hi_ptr": "*bf16", "s_ptr": "*bf16", "y_ptr": "*bf16", "H": "constexpr",
               "R": "constexpr", "C": "constexpr", "B": "constexpr"},
    constexprs={"H": H, "R": R, "C": C, "B": B},
    args=[Arg("lo", IN, "bfloat16", (R, C, H), SCRATCHPAD), Arg("hi", IN, "bfloat16", (R, C, H), SCRATCHPAD),
          Arg("s", IN, "bfloat16", (C, 2 * H), SCRATCHPAD), Arg("y", OUT, "bfloat16", (R, C, 2 * H), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.convert_layout": 1, "affine.vector_store": 1},
               "3-target-specific.mlir": {"memref.alloc": 0, "8xbf16": 0}},
)
