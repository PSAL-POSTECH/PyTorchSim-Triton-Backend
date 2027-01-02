"""A 1x1 convolution of ResNet-50 with its batch norm and relu, of one image whose lines are cut in 8 pieces, [line,
column, piece, channel] with a channel a lane: the columns behind the image are masked out of the input and of the
result. The mask, [column, piece], lies in one lane and is spread over all of them. Written by hand: an operation of the
model as XLA compiles it, which PyTorchSim does not build yet."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

#: Lines, columns of a piece, channels in and out, columns of the image, rows of the mask: whole lines, 8 at least.
LINES, WIDE, K, N, COLUMNS, R = 14, 2, 1024, 512, 14, 16
ROWS = LINES * WIDE * 8


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, vcix

    @triton.jit
    def conv1x1_of_pieces(A, B, KEPT, SCALE, SHIFT, OUT, ROWS: tl.constexpr, R: tl.constexpr, K: tl.constexpr,
                          N: tl.constexpr, GROUPS: tl.constexpr):
        """ROWS of [line, column, piece] as GROUPS of R, the rows the mask has."""
        g = tl.arange(0, GROUPS)[:, None, None]
        r = tl.arange(0, R)[None, :, None]
        k = tl.arange(0, K)
        n = tl.arange(0, N)
        a = tl.load(A + ((g * R + r) * K + k[None, None, :]), mask=g < ROWS // R, other=0.0)
        b = tl.load(B + k[:, None] * N + n[None, :])
        # Lane 0's copy of the mask spread over the lanes, by the cross-lane unit.
        kept = tl.load(KEPT + tl.arange(0, R)[:, None] * 128 + tl.arange(0, 128)[None, :])
        vcix("iv", opcode=3, imm=1, args=[kept], layout=lane_layout((1, 0)))
        kept = vcix("v.i", opcode=1, imm=1, args=[], layout=lane_layout((1, 0)), out=(R, 128), dtype=tl.int32)
        kept = kept.to(tl.int16)[None, :, None, :]
        a = a.to(tl.int16, bitcast=True) & tl.broadcast_to(kept, (1, R, K // 128, 128)).reshape(1, R, K)
        y = tl.dot(a.to(tl.bfloat16, bitcast=True).reshape(GROUPS * R, K), b).reshape(GROUPS, R, N)
        scale = tl.load(SCALE + n)[None, None, :]
        shift = tl.load(SHIFT + n)[None, None, :]
        y = tl.maximum((y * scale + shift).to(tl.bfloat16), 0.0, tl.PropagateNan.ALL).to(tl.bfloat16)
        y = y.to(tl.int16, bitcast=True) & tl.broadcast_to(kept, (1, R, N // 128, 128)).reshape(1, R, N)
        tl.store(OUT + ((g * R + r) * N + n[None, None, :]), y.to(tl.bfloat16, bitcast=True), mask=g < ROWS // R)

    return conv1x1_of_pieces


def inside(torch):
    """Which [column, piece] the image has."""
    return (torch.arange(8)[None] * WIDE + torch.arange(WIDE)[:, None] < COLUMNS).reshape(-1)


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"A": torch.randn(ROWS, K, generator=g).relu().bfloat16(),
            "B": (torch.randn(K, N, generator=g) * 0.05).bfloat16(),
            "KEPT": -inside(torch).int().repeat(R // (WIDE * 8))[:, None].repeat(1, 128),
            "SCALE": torch.rand(N, generator=g) + 0.5, "SHIFT": torch.randn(N, generator=g)}


def reference(inputs):
    import torch
    kept = inside(torch).repeat(LINES)[:, None]
    y = (inputs["A"].float() * kept) @ inputs["B"].float()
    return {"OUT": (torch.relu(y * inputs["SCALE"] + inputs["SHIFT"]) * kept).bfloat16()}


def on_chip(name, role, dtype, *shape):
    return Arg(name, role, dtype, shape, SCRATCHPAD, assigned=True)


SPEC = KernelSpec(
    name="conv1x1_of_pieces", kernel=kernel,
    signature={"A": "*bf16", "B": "*bf16", "KEPT": "*i32", "SCALE": "*fp32", "SHIFT": "*fp32", "OUT": "*bf16",
               **{k: "constexpr" for k in ("ROWS", "R", "K", "N", "GROUPS")}},
    constexprs={"ROWS": ROWS, "R": R, "K": K, "N": N, "GROUPS": 1 << (ROWS // R - 1).bit_length()},
    args=[on_chip("A", IN, "bfloat16", ROWS, K), on_chip("B", IN, "bfloat16", K, N),
          on_chip("KEPT", IN, "int32", R, 128), on_chip("SCALE", IN, "float32", N), on_chip("SHIFT", IN, "float32", N),
          on_chip("OUT", OUT, "bfloat16", ROWS, N)],
    grid=(1, 1, 1), parallel_axes=("z", "y", "x"), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=5e-2,
)
