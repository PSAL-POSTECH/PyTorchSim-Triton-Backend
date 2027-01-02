"""The sum of each row of 448 in a tile of 512 that starts at column pid * 512, as Inductor writes a tile's columns,
beside a store to the scratchpad that puts the columns on the lanes. eliminate-unread-padding cuts the tiles to 448
columns. Breaks if the sum's mask is not read past the tile's start, or behind the conversion to rows on the lanes."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, B = 128, 448, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_padding_past_an_offset(x_ptr, o_ptr, s_ptr, R: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
        r = tl.arange(0, R)[:, None]
        c = (tl.program_id(0) * B + tl.arange(0, B))[None, :]
        mask = c < C
        y = tl.load(x_ptr + r * C + c, mask, other=0.0) * 3.0
        tl.store(o_ptr + r * C + c, y, mask)
        tl.store(s_ptr + r, tl.sum(tl.where(mask, y, 0.0), 1)[:, None])

    return reduce_padding_past_an_offset


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, C, generator=g)}


def reference(inputs):
    y = inputs["x"] * 3
    return {"o": y, "s": y.sum(1)}


SPEC = KernelSpec(
    name="reduce_padding_past_an_offset", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "s_ptr": "*fp32", "R": "constexpr", "C": "constexpr",
               "B": "constexpr"},
    constexprs={"R": R, "C": C, "B": B},
    args=[Arg("x", IN, "float32", (R, C)), Arg("o", OUT, "float32", (R, C), SCRATCHPAD),
          Arg("s", OUT, "float32", (R,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-3,
    expect_ir={"2-target-independent.mlir": {"memref<128x512xf32": 0, "memref<512x128xf32": 0}},
)
