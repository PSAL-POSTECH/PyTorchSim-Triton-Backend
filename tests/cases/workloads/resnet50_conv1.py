"""ResNet-50's first convolution, 7 x 7 with stride 2 over 3 channels, with its batch norm and relu, as PyTorchSim's
kernel has it (32 of its 112 output rows): a kernel row's 21 values are one run of an image row, four rows a dot; the
border columns, whose runs the padding cuts, are tiles with the columns outermost, written to the output's slot. Breaks
if a border tile is stored as if its rows came first, or if the 112 columns of a tile of 128 are written past."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

O, H, W, IH, IW, RUN = 64, 32, 112, 64, 224, 21
SLOT, BH, BW = 128, 16, 128


def kernel():
    import triton
    import triton.language as tl
    from triton.experimental.gluon.language import BlockedLayout
    from triton.language.extra.pytorchsim import layout_constraint

    @triton.jit
    def weights(w_ptr, first, O: tl.constexpr, RUN: tl.constexpr, SLOT: tl.constexpr):
        """Four kernel rows from `first`, zeros past the seventh."""
        i, at, c = tl.arange(0, 4) + first, tl.arange(0, SLOT), tl.arange(0, O)
        return tl.load(w_ptr + i[:, None, None] * (RUN * O) + at[None, :, None] * O + c[None, None, :],
                       mask=(i < 7)[:, None, None] & (at < RUN)[None, :, None], other=0.0).reshape(4 * SLOT, O)

    @triton.jit
    def inner(x_ptr, h, w, live, IH: tl.constexpr, IW: tl.constexpr, RUN: tl.constexpr, SLOT: tl.constexpr):
        """The runs of the image rows `h` for the output columns `w`, zeros where not `live`."""
        at = tl.arange(0, SLOT)
        x = tl.load(x_ptr + h[:, None, None] * (3 * IW) + (w * 2 - 3)[None, :, None] * 3 + at[None, None, :], other=0.0,
                    mask=((h >= 0) & (h < IH))[:, None, None] & live[None, :, None] & (at < RUN)[None, None, :])
        return x.reshape(x.shape[0] * x.shape[1], SLOT)

    @triton.jit
    def border(x_ptr, h, FIRST: tl.constexpr, IH: tl.constexpr, IW: tl.constexpr, RUN: tl.constexpr,
               SLOT: tl.constexpr):
        """The runs of the image rows `h` from pixel FIRST on, zeros outside the image."""
        at = tl.arange(0, SLOT)
        inside = (at >= max(0, -3 * FIRST)) & (at < min(RUN, 3 * (IW - FIRST)))
        return tl.load(x_ptr + h[:, None] * (3 * IW) + (at + 3 * FIRST)[None, :],
                       mask=((h >= 0) & (h < IH))[:, None] & inside[None, :], other=0.0)

    @triton.jit
    def inner_rows(x_ptr, h, w, live, LAST: tl.constexpr, IH: tl.constexpr, IW: tl.constexpr, RUN: tl.constexpr,
                   SLOT: tl.constexpr):
        """Four kernel rows' `inner` side by side, a dot's rows, the last of them zeros where not LAST."""
        a = inner(x_ptr, h, w, live, IH, IW, RUN, SLOT)
        b = inner(x_ptr, h + 1, w, live, IH, IW, RUN, SLOT)
        c = inner(x_ptr, h + 2, w, live, IH, IW, RUN, SLOT)
        d = inner(x_ptr, h + 3, w, live, IH, IW, RUN, SLOT) if LAST else tl.zeros_like(c)
        return tl.join(tl.join(a, b), tl.join(c, d)).permute(0, 3, 2, 1).reshape(a.shape[0], 4 * SLOT)

    @triton.jit
    def border_rows(x_ptr, h, FIRST: tl.constexpr, LAST: tl.constexpr, IH: tl.constexpr, IW: tl.constexpr,
                    RUN: tl.constexpr, SLOT: tl.constexpr):
        """Four kernel rows' `border` joined, the last of them zeros where not LAST."""
        a, b = border(x_ptr, h, FIRST, IH, IW, RUN, SLOT), border(x_ptr, h + 1, FIRST, IH, IW, RUN, SLOT)
        c = border(x_ptr, h + 2, FIRST, IH, IW, RUN, SLOT)
        d = border(x_ptr, h + 3, FIRST, IH, IW, RUN, SLOT) if LAST else tl.zeros_like(c)
        return tl.join(tl.join(a, b), tl.join(c, d))

    @triton.jit
    def left_rows(x_ptr, h, LAST: tl.constexpr, IH: tl.constexpr, IW: tl.constexpr, RUN: tl.constexpr,
                  SLOT: tl.constexpr):
        """The two left columns' `border_rows`, a dot's rows with the columns outermost."""
        x = tl.join(border_rows(x_ptr, h, -3, LAST, IH, IW, RUN, SLOT),
                    border_rows(x_ptr, h, -1, LAST, IH, IW, RUN, SLOT))
        return x.permute(4, 0, 3, 2, 1).reshape(2 * x.shape[0], 4 * SLOT)

    @triton.jit
    def resnet50_conv1(x_ptr, w_ptr, m_ptr, s_ptr, o_ptr, O: tl.constexpr, W: tl.constexpr, IH: tl.constexpr,
                       IW: tl.constexpr, RUN: tl.constexpr, SLOT: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
        oh, ow = tl.program_id(0) * BH + tl.arange(0, BH), tl.arange(0, BW)
        h, live = oh * 2 - 3, (ow >= 2) & (ow < W - 1)
        w_0, w_4 = weights(w_ptr, 0, O, RUN, SLOT), weights(w_ptr, 4, O, RUN, SLOT)
        c = tl.arange(0, O)[None, None, :]
        mean, scale = tl.load(m_ptr + c).to(tl.float32), tl.load(s_ptr + c).to(tl.float32)
        for part in tl.static_range(3):
            if part == 0:
                acc = tl.dot(inner_rows(x_ptr, h, ow, live, True, IH, IW, RUN, SLOT), w_0)
                acc = tl.dot(inner_rows(x_ptr, h + 4, ow, live, False, IH, IW, RUN, SLOT), w_4, acc)
                acc = acc.reshape(BH, BW, O)
                row, column, mask = oh[:, None, None], ow[None, :, None], live[None, :, None]
            elif part == 1:
                acc = tl.dot(left_rows(x_ptr, h, True, IH, IW, RUN, SLOT), w_0)
                acc = tl.dot(left_rows(x_ptr, h + 4, False, IH, IW, RUN, SLOT), w_4, acc).reshape(2, BH, O)
                row, column = oh[None, :, None], tl.arange(0, 2)[:, None, None]
                mask = column < 2
            else:
                x = border_rows(x_ptr, h, 2 * W - 5, True, IH, IW, RUN, SLOT)
                acc = tl.dot(x.permute(0, 3, 2, 1).reshape(BH, 4 * SLOT), w_0)
                x = border_rows(x_ptr, h + 4, 2 * W - 5, False, IH, IW, RUN, SLOT)
                acc = tl.dot(x.permute(0, 3, 2, 1).reshape(BH, 4 * SLOT), w_4, acc).reshape(1, BH, O)
                row, column = oh[None, :, None], (tl.arange(0, 1) + W - 1)[:, None, None]
                mask = column < W
            acc = layout_constraint(acc, BlockedLayout([1, 1, 1], [1, 1, 128], [1, 1, 1], [1, 0, 2]))
            tl.store(o_ptr + (c + O * column + W * O * row), tl.maximum(acc * scale + mean, 0.0).to(tl.bfloat16),
                     mask=mask)

    return resnet50_conv1


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(IH, IW, 3, generator=g).to(torch.bfloat16),
            "w": (torch.randn(7, RUN, O, generator=g) / 12).to(torch.bfloat16),
            "m": torch.randn(O, generator=g).to(torch.bfloat16), "s": torch.rand(O, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    x = inputs["x"].float().reshape(1, IH, IW, 3).permute(0, 3, 1, 2)
    w = inputs["w"].float().reshape(7, 7, 3, O).permute(3, 2, 0, 1)
    y = torch.conv2d(x, w, stride=2, padding=3)[0].permute(1, 2, 0)
    return {"o": torch.relu(y * inputs["s"].float() + inputs["m"].float()).to(torch.bfloat16)}


SPEC = KernelSpec(
    name="resnet50_conv1", kernel=kernel,
    signature={**{f"{k}_ptr": "*bf16" for k in "xwmso"},
               **{k: "constexpr" for k in ("O", "W", "IH", "IW", "RUN", "SLOT", "BH", "BW")}},
    constexprs={"O": O, "W": W, "IH": IH, "IW": IW, "RUN": RUN, "SLOT": SLOT, "BH": BH, "BW": BW},
    args=[Arg("x", IN, "bfloat16", (IH, IW, 3)), Arg("w", IN, "bfloat16", (7, RUN, O)), Arg("m", IN, "bfloat16", (O,)),
          Arg("s", IN, "bfloat16", (O,)), Arg("o", OUT, "bfloat16", (H, W, O), SCRATCHPAD)],
    grid=(H // BH,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-2,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.convert_layout": 0, "pytorchsim.dot": 3,
                                             "pytorchsim.fused_dot": 3}},
)
