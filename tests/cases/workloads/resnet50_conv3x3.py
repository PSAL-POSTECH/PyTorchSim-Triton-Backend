"""ResNet-50's 3 x 3 convolution of layer 3 with its batch norm and relu, as PyTorchSim's kernel has it: nine taps, each
a load of the image and one of its weights, then a dot a tap, every tensor in the scratchpad (Arg.memory), pixels
outside the image masked to zero. A tap's tile starts a row or a column before the image's slot. Breaks if a tap's
pixels are copied or laid out anew, or if the 14 rows and columns of a tile of 16 are read or written past."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec


def spec(channels, size, stride=1, expect_ir=None):
    """The KernelSpec of `channels` to `channels` over an output of `size` x `size` pixels."""
    C, H, IH, B = channels, size, size * stride, 1 << (size - 1).bit_length()

    def kernel():
        import triton
        import triton.language as tl

        @triton.jit
        def pixels(x_ptr, at, c, tap: tl.constexpr, C: tl.constexpr, H: tl.constexpr, IH: tl.constexpr,
                   S: tl.constexpr):
            """The image under tap `tap` of the output rows and columns `at`, a pixel a row."""
            h, w = at * S + tap // 3 - 1, at * S + tap % 3 - 1
            x = tl.load(x_ptr + (h[:, None, None] * IH + w[None, :, None]) * C + c[None, None, :], other=0.0,
                        mask=((h >= 0) & (h < IH) & (at < H))[:, None, None]
                        & ((w >= 0) & (w < IH) & (at < H))[None, :, None])
            return x.reshape(x.shape[0] * x.shape[1], C)

        @triton.jit
        def weights(w_ptr, c, tap: tl.constexpr, C: tl.constexpr):
            return tl.load(w_ptr + (tap * C + c[:, None]) * C + c[None, :])

        @triton.jit
        def resnet50_conv3x3(x_ptr, w_ptr, m_ptr, s_ptr, o_ptr, C: tl.constexpr, H: tl.constexpr, IH: tl.constexpr,
                             S: tl.constexpr, B: tl.constexpr):
            at, c = tl.arange(0, B), tl.arange(0, C)
            x = (pixels(x_ptr, at, c, 0, C, H, IH, S), pixels(x_ptr, at, c, 1, C, H, IH, S),
                 pixels(x_ptr, at, c, 2, C, H, IH, S), pixels(x_ptr, at, c, 3, C, H, IH, S),
                 pixels(x_ptr, at, c, 4, C, H, IH, S), pixels(x_ptr, at, c, 5, C, H, IH, S),
                 pixels(x_ptr, at, c, 6, C, H, IH, S), pixels(x_ptr, at, c, 7, C, H, IH, S),
                 pixels(x_ptr, at, c, 8, C, H, IH, S))
            w = (weights(w_ptr, c, 0, C), weights(w_ptr, c, 1, C), weights(w_ptr, c, 2, C), weights(w_ptr, c, 3, C),
                 weights(w_ptr, c, 4, C), weights(w_ptr, c, 5, C), weights(w_ptr, c, 6, C), weights(w_ptr, c, 7, C),
                 weights(w_ptr, c, 8, C))
            m, s = tl.load(m_ptr + c)[None, None, :].to(tl.float32), tl.load(s_ptr + c)[None, None, :].to(tl.float32)
            acc = tl.zeros((B * B, C), dtype=tl.float32)
            for tap in tl.static_range(9):
                acc = tl.dot(x[tap], w[tap], acc)
            tl.store(o_ptr + (at[:, None, None] * H + at[None, :, None]) * C + c[None, None, :],
                     tl.maximum(acc.reshape(B, B, C) * s + m, 0.0).to(tl.bfloat16),
                     mask=((at < H)[:, None] & (at < H)[None, :])[:, :, None])

        return resnet50_conv3x3

    def make_inputs(torch, seed=0):
        g = torch.Generator().manual_seed(seed)
        return {"x": torch.randn(IH, IH, C, generator=g).to(torch.bfloat16),
                "w": (torch.randn(9 * C, C, generator=g) / 48).to(torch.bfloat16),
                "m": torch.randn(C, generator=g).to(torch.bfloat16), "s": torch.rand(C, generator=g).to(torch.bfloat16)}

    def reference(inputs):
        import torch
        x = inputs["x"].float().reshape(1, IH, IH, C).permute(0, 3, 1, 2)
        w = inputs["w"].float().reshape(3, 3, C, C).permute(3, 2, 0, 1)
        y = torch.conv2d(x, w, stride=stride, padding=1)[0].permute(1, 2, 0)
        return {"o": torch.relu(y * inputs["s"].float() + inputs["m"].float()).to(torch.bfloat16)}

    return KernelSpec(
        name="resnet50_conv3x3", kernel=kernel,
        signature={**{f"{k}_ptr": "*bf16" for k in "xwmso"}, **{k: "constexpr" for k in ("C", "H", "IH", "S", "B")}},
        constexprs={"C": C, "H": H, "IH": IH, "S": stride, "B": B},
        args=[Arg("x", IN, "bfloat16", (IH, IH, C), SCRATCHPAD), Arg("w", IN, "bfloat16", (9 * C, C), SCRATCHPAD),
              Arg("m", IN, "bfloat16", (C,), SCRATCHPAD), Arg("s", IN, "bfloat16", (C,), SCRATCHPAD),
              Arg("o", OUT, "bfloat16", (H, H, C), SCRATCHPAD)],
        grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-2, expect_ir=expect_ir or {})


SPEC = spec(256, 14, expect_ir={"2-target-independent.mlir": {
    "pytorchsim.transfer": 0, "pytorchsim.convert_layout": 0, "linalg.generic": 0, "pytorchsim.dot": 8,
    "pytorchsim.fused_dot": 1, "pytorchsim.padded_view": 9}})
