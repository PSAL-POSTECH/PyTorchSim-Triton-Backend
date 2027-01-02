"""The maximum of a, 9 x 3 x 8 rows of 24 in the scratchpad (Arg.memory), and b, 9 x 2 x 7 of 24 there, each in a tile
of 4 x 16 x 8 rows of 128, multiplied by w, 24 x 40, as a tap of a convolution is. Breaks if the columns past a slot's
24, or an axis past its rows, change the tile's layout: the tile is then turned over, a move for a few elements each."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, K, N = 9, 24, 40
A, B = (3, 8), (2, 7)


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_padded_past_its_columns(a_ptr, b_ptr, w_ptr, y_ptr, H: tl.constexpr, K: tl.constexpr,
                                                         N: tl.constexpr):
        w, h = tl.arange(0, 4)[:, None, None, None], tl.arange(0, 16)[None, :, None, None]
        n, k, c = tl.arange(0, 8)[None, None, :, None], tl.arange(0, 128), tl.arange(0, 64)
        at = k[None, None, None, :]
        live = (h < H) & (at < K)
        a = tl.load(a_ptr + w + n * 3 + h * 24 + at * 216, mask=live & (w < 3), other=0.0)
        b = tl.load(b_ptr + w + n * 2 + h * 14 + at * 126, mask=live & (w < 2) & (n < 7), other=0.0)
        x = tl.reshape(tl.maximum(a, b).to(tl.bfloat16), (512, 128))
        by = tl.load(w_ptr + k[:, None] * N + c[None, :], mask=(k[:, None] < K) & (c[None, :] < N), other=0.0)
        y = tl.reshape(tl.dot(x, by, out_dtype=tl.float32), (4, 16, 8, 64))
        o = c[None, None, None, :]
        tl.store(y_ptr + ((w * 9 + h) * 8 + n) * N + o, y, mask=(h < H) & (w < 3) & (o < N))

    return tile_scratchpad_argument_padded_past_its_columns


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(*s, generator=g).to(torch.bfloat16)
            for k, s in (("a", (K, H, A[1], A[0])), ("b", (K, H, B[1], B[0])), ("w", (K, N)))}


def reference(inputs):
    import torch
    tiles = [torch.zeros(K, H, 8, 3) for _ in range(2)]
    for tile, x, (w, n) in zip(tiles, (inputs["a"], inputs["b"]), (A, B)):
        tile[:, :, :n, :w] = x.view(K, H, n, w).float()
    y = torch.einsum("khnw,kc->whnc", torch.maximum(*tiles), inputs["w"].view(K, N).float())
    return {"y": y.reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_padded_past_its_columns", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*fp32",
               **dict.fromkeys(("H", "K", "N"), "constexpr")},
    constexprs={"H": H, "K": K, "N": N},
    args=[Arg("a", IN, "bfloat16", (K * H * 24,), SCRATCHPAD, sizes=(H, 3, 8, K), strides=(24, 1, 3, 216),
              assigned=True),
          Arg("b", IN, "bfloat16", (K * H * 14,), SCRATCHPAD, sizes=(H, 2, 7, K), strides=(14, 1, 2, 126),
              assigned=True),
          Arg("w", IN, "bfloat16", (K, N)),
          Arg("y", OUT, "float32", (H * 3 * 8 * N,), SCRATCHPAD, sizes=(3, H, 8, N), strides=(72 * N, 8 * N, N, 1),
              assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.convert_layout": 0}},
)
