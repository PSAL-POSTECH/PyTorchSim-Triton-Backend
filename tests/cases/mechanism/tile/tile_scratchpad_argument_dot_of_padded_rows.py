"""The dot of a 5x3 convolution's last tap with the edges of an image's strips, whose tile starts in the third row, a
pixel before the edge: the tile of the second image, whose masks leave out its first and last pixels, ends past its
tensor and still reads the last pixel of every row."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

B, H, S, W, C, K = 2, 9, 7, 2, 24, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def dot_of_padded_rows_kernel(x_ptr, w_ptr, out_ptr, H: tl.constexpr, S: tl.constexpr, W: tl.constexpr,
                                  C: tl.constexpr, K: tl.constexpr):
        b = tl.program_id(0)
        x, y = tl.arange(0, 4)[:, None, None, None], tl.arange(0, 16)[None, :, None, None] + 2
        s, c = tl.arange(0, 8)[None, None, :, None], tl.arange(0, 128)
        at = x - 1 + W * s + W * S * y + W * S * H * (c[None, None, None, :] + C * b)
        inside = (x - 1 >= 0) & (x - 1 < W) & (s < S) & (y < H) & (c[None, None, None, :] < C)
        pixels = tl.load(x_ptr + at, inside, other=0.0)
        k = tl.arange(0, K)[None, :]
        weights = tl.load(w_ptr + c[:, None] * K + k, c[:, None] < C, other=0.0)
        out = tl.dot(tl.reshape(pixels, (512, 128)), weights, out_dtype=tl.float32).to(tl.bfloat16)
        tl.store(out_ptr + K * (512 * b + tl.arange(0, 512)[:, None]) + k, out)

    return dot_of_padded_rows_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(B, C, H, S, W, generator=g).to(torch.bfloat16),
            "w": torch.randn(C, K, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    tile = torch.nn.functional.pad(inputs["x"][:, :, 2:].float(), (1, 1, 0, 1, 0, 9)).permute(0, 4, 2, 3, 1)
    return {"out": (tile.reshape(B, 512, C) @ inputs["w"].float()).to(torch.bfloat16)}


SPEC = KernelSpec(
    name="dot_of_padded_rows_kernel",
    kernel=kernel,
    signature={**{p: "*bf16" for p in ("x_ptr", "w_ptr", "out_ptr")},
               **{c: "constexpr" for c in ("H", "S", "W", "C", "K")}},
    constexprs=dict(H=H, S=S, W=W, C=C, K=K),
    args=[Arg("x", IN, "bfloat16", (B, C, H, S, W), SCRATCHPAD, sizes=(H, W, B, S, C),
              strides=(W * S, 1, W * S * H * C, W, W * S * H), assigned=True),
          Arg("w", IN, "bfloat16", (C, K)), Arg("out", OUT, "bfloat16", (B, 512, K))],
    grid=(B,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-2,
)
