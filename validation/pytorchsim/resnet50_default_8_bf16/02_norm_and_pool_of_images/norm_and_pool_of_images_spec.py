"""The batch norm, the relu and the 3x3 max pool with stride 2 behind ResNet-50's first convolution, of 8 images, [line,
column, image, channel] with a channel a lane: four windows, each normalized once, with zeros where the image has no
line or column, then the maximum of nine values. Written by hand: an operation of the model as XLA compiles it, which
PyTorchSim does not build yet."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

SIDE, WINDOW = 112, 28


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def norm_and_pool_of_images(Y, SCALE, SHIFT, S, OUT, LINES: tl.constexpr, COLUMNS: tl.constexpr,
                                WINDOW: tl.constexpr, BLOCK: tl.constexpr):
        LANES: tl.constexpr = lane_layout([3, 2, 1, 0])
        WIDE: tl.constexpr = 2 * BLOCK
        SIDE: tl.constexpr = 2 * WINDOW + 1
        n = tl.arange(0, 8)[None, None, :, None]
        c = tl.arange(0, 64)[None, None, None, :]
        h = tl.arange(0, WIDE)[:, None, None, None]
        w = tl.arange(0, WIDE)[None, :, None, None]
        oh = tl.arange(0, BLOCK)[:, None, None, None]
        ow = tl.arange(0, BLOCK)[None, :, None, None]
        scale = tl.load(SCALE + tl.arange(0, 64)).to(tl.float32)[None, None, None, :]
        shift = tl.load(SHIFT + tl.arange(0, 64)).to(tl.float32)[None, None, None, :]
        for top in tl.static_range(0, LINES // 2, WINDOW):
            for left in tl.static_range(0, COLUMNS // 2, WINDOW):
                if top == 0:
                    tl.store(S + (w * 8 + n) * 64 + c, tl.zeros((1, WIDE, 8, 64), dtype=tl.float32), mask=w < SIDE)
                if left == 0:
                    tl.store(S + (h * SIDE * 8 + n) * 64 + c, tl.zeros((WIDE, 1, 8, 64), dtype=tl.float32),
                             mask=h < SIDE)
                of = (h < SIDE - (top == 0)) & (w < SIDE - (left == 0))
                line, column = 2 * top - 1 + (top == 0) + h, 2 * left - 1 + (left == 0) + w
                y = tl.load(Y + ((line * COLUMNS + column) * 8 + n) * 64 + c, mask=of)
                y = layout_constraint(y, LANES).to(tl.float32) * scale + shift
                tl.store(S + (((h + (top == 0)) * SIDE + w + (left == 0)) * 8 + n) * 64 + c,
                         tl.maximum(y, 0.0, tl.PropagateNan.ALL), mask=of)
                of = (oh < WINDOW) & (ow < WINDOW)
                best = tl.load(S + ((2 * oh * SIDE + 2 * ow) * 8 + n) * 64 + c, mask=of)
                for t in tl.static_range(1, 9):
                    tap = tl.load(S + (((2 * oh + t // 3) * SIDE + 2 * ow + t % 3) * 8 + n) * 64 + c, mask=of)
                    best = tl.maximum(best, tap, tl.PropagateNan.ALL)
                best = layout_constraint(best, LANES)
                tl.store(OUT + (((top + oh) * (COLUMNS // 2) + left + ow) * 8 + n) * 64 + c, best.to(tl.bfloat16),
                         mask=of)

    return norm_and_pool_of_images


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"Y": torch.randn(SIDE, SIDE, 8, 64, generator=g).bfloat16(),
            "SCALE": (torch.rand(64, generator=g) + 0.5).bfloat16(), "SHIFT": torch.randn(64, generator=g).bfloat16(),
            "S": torch.zeros(2 * WINDOW + 1, 2 * WINDOW + 1, 8, 64)}


def reference(inputs):
    import torch
    y = torch.relu(inputs["Y"].float() * inputs["SCALE"].float() + inputs["SHIFT"].float())
    out = torch.nn.functional.max_pool2d(y.permute(2, 3, 0, 1), 3, 2, 1)
    return {"OUT": out.permute(2, 3, 0, 1).contiguous().bfloat16()}


def on_chip(name, role, dtype, *shape):
    return Arg(name, role, dtype, shape, SCRATCHPAD, assigned=True)


SPEC = KernelSpec(
    name="norm_and_pool_of_images", kernel=kernel,
    signature={"Y": "*bf16", "SCALE": "*bf16", "SHIFT": "*bf16", "S": "*fp32", "OUT": "*bf16",
               **{k: "constexpr" for k in ("LINES", "COLUMNS", "WINDOW", "BLOCK")}},
    constexprs={"LINES": SIDE, "COLUMNS": SIDE, "WINDOW": WINDOW, "BLOCK": 32},
    args=[on_chip("Y", IN, "bfloat16", SIDE, SIDE, 8, 64), on_chip("SCALE", IN, "bfloat16", 64),
          on_chip("SHIFT", IN, "bfloat16", 64), on_chip("S", IN, "float32", 2 * WINDOW + 1, 2 * WINDOW + 1, 8, 64),
          on_chip("OUT", OUT, "bfloat16", SIDE // 2, SIDE // 2, 8, 64)],
    grid=(1, 1, 1), parallel_axes=("z", "y", "x"), reference=reference, make_inputs=make_inputs, rtol=1e-2, atol=1e-2,
)
