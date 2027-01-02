"""ResNet-50's first convolution, 7 x 7 with stride 2, of one image cut in 8 pieces of 32 columns, [line, column,
colour, piece] with a piece a lane, with its batch norm and relu; the first columns of the next piece are beside a piece
(BORDER). Windows of 32 lines of the output, the last of 16: a window's input is copied with its padding, twice, half a
line of 32 rows apart; an output's 49 taps of 3 colours are laid one under the other, a register's rows out of the taps
that hold them; the values then go to the lanes, for a product of 147 values. The last piece, which lies behind the
image, is masked out of the result. Written by hand: an operation of the model as XLA compiles it, which PyTorchSim does
not build yet."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

LINES, WH = 224, 32
#: The rows of a window's two copies: 2 * WH + 5 lines of 40 columns of 4 colours.
COPIES = 2 * ((2 * WH + 5) * 40 * 4 + 16)


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def tap(S, j, n, oh, ow, SW: tl.constexpr, ROW: tl.constexpr, E: tl.constexpr, SECOND: tl.constexpr,
            TAP: tl.constexpr, K: tl.constexpr):
        """16 rows of the window laid so that tap TAP's 3 colours lie where rows ROW .. ROW + 15 of the 49 taps want
        them, of which the first K are wanted. Columns are E past a multiple of 4; a read that would pass a line of 32
        rows is made of the window's second copy, SECOND rows on, which is half a line off."""
        return tl.load(S + ((2 * oh + TAP // 7) * SW + 2 * ow + TAP % 7) * 512 + (
            j + ROW - 3 * TAP + SECOND * (((2 * E + TAP % 7) * 4 + ROW - 3 * TAP) % 32 + K > 32)) * 128 + n)

    @triton.jit
    def rows_of_taps(S, j, n, oh, ow, SW: tl.constexpr, ROW: tl.constexpr, E: tl.constexpr, SECOND: tl.constexpr):
        """Rows ROW .. ROW + 15 of an output's 49 taps of 3 colours, and those 48 and 96 rows on, which cut their taps
        alike: read as the last tap they hold lies there, then as each tap before it does, down to that tap's last
        row."""
        LAST: tl.constexpr = (ROW + 15) // 3
        a = tap(S, j, n, oh, ow, SW, ROW, E, SECOND, LAST, 16)
        b = tap(S, j, n, oh, ow, SW, ROW + 48, E, SECOND, LAST + 16, 16)
        c = tap(S, j, n, oh, ow, SW, ROW + 96, E, SECOND, LAST + 32, 16)
        for i in tl.static_range(1, 6):
            if LAST - i >= ROW // 3:
                first = j.to(tl.int16) < tl.full((1, 1, 1, 1), 3 * (LAST - i) + 3 - ROW, tl.int16)
                a = tl.where(first, tap(S, j, n, oh, ow, SW, ROW, E, SECOND, LAST - i,
                                        3 * (LAST - i) + 3 - ROW), a)
                b = tl.where(first, tap(S, j, n, oh, ow, SW, ROW + 48, E, SECOND, LAST + 16 - i,
                                        3 * (LAST - i) + 3 - ROW), b)
                c = tl.where(first, tap(S, j, n, oh, ow, SW, ROW + 96, E, SECOND, LAST + 32 - i,
                                        3 * (LAST - i) + 3 - ROW), c)
        return a, b, c

    @triton.jit
    def window(first, w_0, w_1, X, BORDER, SCALE, SHIFT, S, T, R, OUT, LINES: tl.constexpr, WH: tl.constexpr):
        """WH lines of the output from line `first` on: 32 columns of each piece and 5 of the next, 3 lines before and 2
        behind."""
        SW: tl.constexpr = 40
        SH: tl.constexpr = 2 * WH + 5
        SECOND: tl.constexpr = SH * SW * 4 + 16
        LANES: tl.constexpr = lane_layout([3, 2, 1, 0])
        n = tl.arange(0, 128)[None, None, None, :]
        rgb = tl.arange(0, 4)[None, None, :, None]
        h = tl.arange(0, 4 * WH)[:, None, None, None]
        w = tl.arange(0, 32)[None, :, None, None]
        b = tl.arange(0, 8)[None, :, None, None]
        oh = tl.arange(0, WH)[:, None, None, None]
        ow = tl.arange(0, 16)[None, :, None, None]
        j = tl.arange(0, 16)[None, None, :, None]
        j16 = j.to(tl.int16)
        k = tl.arange(0, 128)
        c = tl.arange(0, 64)
        piece = tl.arange(0, 8)[None, None, :, None]
        # Zeros where the image has no line.
        line = 2 * first - 3 + h
        inside = (h < SH) & (line >= 0) & (line < LINES)
        x = layout_constraint(tl.load(X + (line * 32 + w) * 512 + rgb * 128 + n, mask=inside, other=0.0), LANES)
        edge = layout_constraint(tl.load(BORDER + (line * 8 + b) * 512 + rgb * 128 + n, mask=inside, other=0.0), LANES)
        for copy in tl.static_range(0, 2):
            tl.store(S + copy * SECOND * 128 + (h * SW + w) * 512 + rgb * 128 + n, x, mask=h < SH)
            tl.store(S + copy * SECOND * 128 + (h * SW + 32 + b) * 512 + rgb * 128 + n, edge, mask=h < SH)
        for e in tl.static_range(0, 4):
            at = 4 * tl.arange(0, 4)[None, :, None, None] + e
            for g in tl.static_range(0, 3):
                r0, r1, r2 = rows_of_taps(S, j, n, oh, at, SW, 16 * g, e, SECOND)
                tl.store(T + ((oh * 16 + at) * 128 + 48 * g + j) * 128 + n, layout_constraint(r0, LANES))
                tl.store(T + ((oh * 16 + at) * 128 + 48 * g + 16 + j) * 128 + n, layout_constraint(r1, LANES))
                if g < 2:
                    tl.store(T + ((oh * 16 + at) * 128 + 48 * g + 32 + j) * 128 + n, layout_constraint(r2, LANES))
                else:
                    tl.store(R + ((oh * 16 + at) * 32 + j) * 128 + n, layout_constraint(r2, LANES))
            last = tl.load(S + ((2 * oh + 6) * SW + 2 * at + 6) * 512
                           + (j + SECOND * ((2 * e + 6) * 4 % 32 > 16)) * 128 + n)
            last = tl.where(j16 < tl.full((1, 1, 1, 1), 3, tl.int16), last, 0.0)
            tl.store(R + ((oh * 16 + at) * 32 + 16 + j) * 128 + n, layout_constraint(last, LANES))
        x_0 = tl.load(T + ((oh * 16 + ow) * 128 + k[None, None, None, :]) * 128 + piece)
        # The last 19 values of four outputs share a turn: each output's are in 32 lanes of its own, over a copy of
        # their weights.
        four = tl.arange(0, 4)[None, :, None, None]
        four = tl.load(R + ((oh * 16 + 4 * four) * 32 + k[None, None, None, :]) * 128 + piece)
        four = layout_constraint(four, LANES)
        own = (k // 32)[None, None, None, None, :] == tl.arange(0, 4)[None, None, :, None, None]
        x_1 = tl.where(own, four[:, :, None, :, :], 0.0)
        y = tl.dot(x_0.reshape(WH * 128, 128), w_0)
        y = tl.dot(x_1.reshape(WH * 128, 128), w_1, y).reshape(WH, 16, 8, 64)
        scale = tl.load(SCALE + c).to(tl.float32)[None, None, None, :]
        shift = tl.load(SHIFT + c).to(tl.float32)[None, None, None, :]
        y = tl.maximum(y * scale + shift, 0.0, tl.PropagateNan.ALL)
        y = tl.where(piece < 7, y, 0.0)
        tl.store(OUT + (((first + oh) * 16 + ow) * 8 + piece) * 64 + c[None, None, None, :], y.to(tl.bfloat16))

    @triton.jit
    def conv1_of_pieces(X, BORDER, W, SCALE, SHIFT, V, S, T, R, OUT, LINES: tl.constexpr, WH: tl.constexpr):
        k = tl.arange(0, 128)
        c = tl.arange(0, 64)
        # Registers 0, 3 and 6 cut their taps alike, and so do 1, 4 and 7, and 2, 5 and 8: they are laid in this order.
        for q in tl.static_range(0, 8):
            tl.store(V + (16 * q + tl.arange(0, 16))[:, None] * 64 + c[None, :],
                     tl.load(W + (16 * (3 * q % 8) + tl.arange(0, 16))[:, None] * 64 + c[None, :]))
        w_0 = tl.load(V + k[:, None] * 64 + c[None, :])
        w_1 = tl.load(W + (128 + k % 32)[:, None] * 64 + c[None, :])
        for first in range(0, LINES // 2 // WH * WH, WH):
            window(first, w_0, w_1, X, BORDER, SCALE, SHIFT, S, T, R, OUT, LINES, WH)
        if LINES // 2 % WH:
            window(LINES // 2 // WH * WH, w_0, w_1, X, BORDER, SCALE, SHIFT, S, T, R, OUT, LINES, LINES // 2 % WH)

    return conv1_of_pieces


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    x, border, w = torch.zeros(256, 32, 4, 128), torch.zeros(LINES, 8, 4, 128), torch.zeros(160, 64)
    x[:LINES, :, :3, :8] = torch.randn(LINES, 32, 3, 8, generator=g)
    border[:, :6, :, :7], w[:147] = x[:LINES, :6, :, 1:8], torch.randn(147, 64, generator=g) * 0.1
    room = {"V": (128, 64), "S": (COPIES, 128), "T": (WH * 16, 128, 128), "R": (WH * 16, 32, 128)}
    return {"X": x.bfloat16(), "BORDER": border.bfloat16(), "W": w.bfloat16(),
            "SCALE": (torch.rand(64, generator=g) + 0.5).bfloat16(), "SHIFT": torch.randn(64, generator=g).bfloat16(),
            **{k: torch.zeros(s).bfloat16() for k, s in room.items()}}


def reference(inputs):
    import torch
    x = torch.cat([inputs["X"][:LINES], inputs["BORDER"][:, :5]], 1)[:, :, :3, :8].permute(3, 2, 0, 1).float()
    w = inputs["W"][:147].reshape(7, 7, 3, 64).permute(3, 2, 0, 1).float()
    y = torch.nn.functional.conv2d(x, w, stride=2, padding=(3, 0)).permute(2, 3, 0, 1)
    y = torch.relu(y * inputs["SCALE"].float() + inputs["SHIFT"].float())
    y[:, :, 7] = 0
    return {"OUT": y.contiguous().bfloat16()}


def on_chip(name, role, *shape):
    return Arg(name, role, "bfloat16", shape, SCRATCHPAD, assigned=True)


SPEC = KernelSpec(
    name="conv1_of_pieces", kernel=kernel,
    signature={**{k: "*bf16" for k in ("X", "BORDER", "W", "SCALE", "SHIFT", "V", "S", "T", "R", "OUT")},
               "LINES": "constexpr", "WH": "constexpr"},
    constexprs={"LINES": LINES, "WH": WH},
    args=[on_chip("X", IN, 256, 32, 4, 128), on_chip("BORDER", IN, LINES, 8, 4, 128), on_chip("W", IN, 160, 64),
          on_chip("SCALE", IN, 64), on_chip("SHIFT", IN, 64), on_chip("V", IN, 128, 64), on_chip("S", IN, COPIES, 128),
          on_chip("T", IN, WH * 16, 128, 128), on_chip("R", IN, WH * 16, 32, 128),
          on_chip("OUT", OUT, LINES // 2, 16, 8, 64)],
    grid=(1, 1, 1), parallel_axes=("z", "y", "x"), reference=reference, make_inputs=make_inputs, rtol=3e-2, atol=3e-2,
)
