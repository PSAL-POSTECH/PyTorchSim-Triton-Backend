"""ResNet-50's first convolution, 7 x 7 with stride 2, of 8 images, [line, column, colour, image] with an image a
lane. A window of 16 x 56 outputs a program: its input is copied with its padding, twice, half a line of 32 rows apart;
an output's 49 taps of 3 colours are laid one under the other, a register's rows out of the taps that hold them; the
values then go to the lanes, for a product of 147 values. Written by hand: an operation of the model as XLA compiles
it, which PyTorchSim does not build yet."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

LINES, COLUMNS, WH, WW = 224, 224, 16, 56
#: The rows of a window's two copies: 2 * WH + 5 lines of 2 * WW + 5 columns, up to a multiple of 8, of 4 colours.
COPIES = 2 * ((2 * WH + 5) * ((2 * WW + 12) // 8 * 8) * 4 + 16)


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
    def columns_of_output(first_h, first_w, first, w_0, w_1, S, T, R, OUT, COLUMNS: tl.constexpr, WH: tl.constexpr,
                          SW: tl.constexpr, SECOND: tl.constexpr, WIDE: tl.constexpr):
        """WIDE columns of a window's output from its column `first` on."""
        LANES: tl.constexpr = lane_layout([3, 2, 1, 0])
        n = tl.arange(0, 128)[None, None, None, :]
        oh = tl.arange(0, WH)[:, None, None, None]
        ow = tl.arange(0, WIDE)[None, :, None, None]
        j = tl.arange(0, 16)[None, None, :, None]
        j16 = j.to(tl.int16)
        k = tl.arange(0, 128)
        c = tl.arange(0, 64)[None, None, None, :]
        image = tl.arange(0, 8)[None, None, :, None]
        for e in tl.static_range(0, 4):
            at = 4 * tl.arange(0, WIDE // 4)[None, :, None, None] + e
            for g in tl.static_range(0, 3):
                r0, r1, r2 = rows_of_taps(S, j, n, oh, first + at, SW, 16 * g, e, SECOND)
                tl.store(T + ((oh * 16 + at) * 128 + 48 * g + j) * 128 + n, layout_constraint(r0, LANES))
                tl.store(T + ((oh * 16 + at) * 128 + 48 * g + 16 + j) * 128 + n, layout_constraint(r1, LANES))
                if g < 2:
                    tl.store(T + ((oh * 16 + at) * 128 + 48 * g + 32 + j) * 128 + n, layout_constraint(r2, LANES))
                else:
                    tl.store(R + ((oh * 16 + at) * 32 + j) * 128 + n, layout_constraint(r2, LANES))
            last = tl.load(S + ((2 * oh + 6) * SW + 2 * (first + at) + 6) * 512
                           + (j + SECOND * ((2 * e + 6) * 4 % 32 > 16)) * 128 + n)
            last = tl.where(j16 < tl.full((1, 1, 1, 1), 3, tl.int16), last, 0.0)
            tl.store(R + ((oh * 16 + at) * 32 + 16 + j) * 128 + n, layout_constraint(last, LANES))
        x_0 = tl.load(T + ((oh * 16 + ow) * 128 + k[None, None, None, :]) * 128 + image)
        # The last 19 values of four outputs share a turn: each output's are in 32 lanes of its own, over a copy of
        # their weights.
        four = tl.arange(0, WIDE // 4)[None, :, None, None]
        four = tl.load(R + ((oh * 16 + 4 * four) * 32 + k[None, None, None, :]) * 128 + image)
        four = layout_constraint(four, LANES)
        own = (k // 32)[None, None, None, None, :] == tl.arange(0, 4)[None, None, :, None, None]
        x_1 = tl.where(own, four[:, :, None, :, :], 0.0)
        y = tl.dot(x_0.reshape(WH * WIDE * 8, 128), w_0)
        y = tl.dot(x_1.reshape(WH * WIDE * 8, 128), w_1, y).reshape(WH, WIDE, 8, 64)
        tl.store(OUT + (((first_h + oh) * (COLUMNS // 2) + first_w + first + ow) * 8 + image) * 64 + c,
                 y.to(tl.bfloat16))

    @triton.jit
    def conv1_of_images(X, W, V, S, T, R, OUT, LINES: tl.constexpr, COLUMNS: tl.constexpr, WH: tl.constexpr,
                        WW: tl.constexpr, BLOCK_W: tl.constexpr):
        SH: tl.constexpr = 2 * WH + 5
        SIDE: tl.constexpr = 2 * WW + 5
        SW: tl.constexpr = (SIDE + 7) // 8 * 8
        SECOND: tl.constexpr = SH * SW * 4 + 16
        k = tl.arange(0, 128)
        c = tl.arange(0, 64)
        # Registers 0, 3 and 6 cut their taps alike, and so do 1, 4 and 7, and 2, 5 and 8: they are laid in this order.
        for q in tl.static_range(0, 8):
            tl.store(V + (16 * q + tl.arange(0, 16))[:, None] * 64 + c[None, :],
                     tl.load(W + (16 * (3 * q % 8) + tl.arange(0, 16))[:, None] * 64 + c[None, :]))
        w_0 = tl.load(V + k[:, None] * 64 + c[None, :])
        w_1 = tl.load(W + (128 + k % 32)[:, None] * 64 + c[None, :])
        # The window, 3 lines and columns before it and 2 behind: zeros where the image has none.
        first_h = tl.program_id(0) * WH
        first_w = tl.program_id(1) * WW
        n = tl.arange(0, 128)[None, None, None, :]
        rgb = tl.arange(0, 4)[None, None, :, None]
        h = tl.arange(0, 4 * WH)[:, None, None, None]
        w = tl.arange(0, 2 * BLOCK_W)[None, :, None, None]
        line = 2 * first_h - 3 + h
        column = 2 * first_w - 3 + w
        window = (h < SH) & (w < SIDE)
        x = tl.load(X + (line * COLUMNS + column) * 512 + rgb * 128 + n,
                    mask=window & (line >= 0) & (line < LINES) & (column >= 0) & (column < COLUMNS), other=0.0)
        x = layout_constraint(x, lane_layout([3, 2, 1, 0]))
        for copy in tl.static_range(0, 2):
            tl.store(S + copy * SECOND * 128 + (h * SW + w) * 512 + rgb * 128 + n, x, mask=window)
        for first in range(0, WW // 16 * 16, 16):
            columns_of_output(first_h, first_w, first, w_0, w_1, S, T, R, OUT, COLUMNS, WH, SW, SECOND, 16)
        if WW % 16:
            columns_of_output(first_h, first_w, WW // 16 * 16, w_0, w_1, S, T, R, OUT, COLUMNS, WH, SW, SECOND, WW % 16)

    return conv1_of_images


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    x, w = torch.zeros(LINES, COLUMNS, 4, 128), torch.zeros(160, 64)
    x[:, :, :3, :8], w[:147] = torch.randn(LINES, COLUMNS, 3, 8, generator=g), torch.randn(147, 64, generator=g) * 0.1
    room = {"V": (128, 64), "S": (COPIES, 128), "T": (WH, 16, 128, 128), "R": (WH, 16, 32, 128)}
    return {"X": x.bfloat16(), "W": w.bfloat16(), **{k: torch.zeros(s).bfloat16() for k, s in room.items()}}


def reference(inputs):
    import torch
    x = inputs["X"][:, :, :3, :8].permute(3, 2, 0, 1).float()
    w = inputs["W"][:147].reshape(7, 7, 3, 64).permute(3, 2, 0, 1).float()
    y = torch.nn.functional.conv2d(x, w, stride=2, padding=3)
    return {"OUT": y.permute(2, 3, 0, 1).contiguous().bfloat16()}


def on_chip(name, role, *shape):
    return Arg(name, role, "bfloat16", shape, SCRATCHPAD, assigned=True)


SPEC = KernelSpec(
    name="conv1_of_images", kernel=kernel,
    signature={**{k: "*bf16" for k in ("X", "W", "V", "S", "T", "R", "OUT")},
               **{k: "constexpr" for k in ("LINES", "COLUMNS", "WH", "WW", "BLOCK_W")}},
    constexprs={"LINES": LINES, "COLUMNS": COLUMNS, "WH": WH, "WW": WW, "BLOCK_W": 64},
    args=[on_chip("X", IN, LINES, COLUMNS, 4, 128), on_chip("W", IN, 160, 64), on_chip("V", IN, 128, 64),
          on_chip("S", IN, COPIES, 128), on_chip("T", IN, WH, 16, 128, 128), on_chip("R", IN, WH, 16, 32, 128),
          on_chip("OUT", OUT, LINES // 2, COLUMNS // 2, 8, 64)],
    grid=(LINES // 2 // WH, COLUMNS // 2 // WW, 1), parallel_axes=("z", "y", "x"), reference=reference,
    make_inputs=make_inputs, rtol=2e-2, atol=2e-2,
)
