"""A rotary embedding: x, T rows of H heads of F features in DRAM, scaled by m, one value a row and head, and w, one a
feature, the halves of F swapped, times c, one value a row and feature; m and c in the scratchpad (Arg.memory).
Breaks if the tile takes the lanes of c, 64 of the 128 its rows fill: c, a small side, is converted, and the tile is
not; m, 32 values a row, has its rows over the lanes as the tile has."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

T, H, F = 256, 32, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rotary_of_a_dram_tile(x_ptr, m_ptr, w_ptr, c_ptr, y_ptr, T: tl.constexpr,
                                                       H: tl.constexpr, F: tl.constexpr, B: tl.constexpr):
        h, f = tl.arange(0, H)[None, :, None], tl.arange(0, F)[None, None, :]
        low, high = f < F // 2, f >= F // 2
        for t0 in range(0, T, B):
            t = t0 + tl.arange(0, B)[:, None, None]
            at, row = t * (H * F) + h * F, t * H + h
            high_half = tl.load(x_ptr + at + f + F // 2, mask=low, other=0.0)
            high_half = high_half * tl.load(m_ptr + row, mask=low, other=0.0)
            high_half = high_half * tl.load(w_ptr + f + F // 2, mask=low, other=0.0)
            low_half = tl.load(x_ptr + at + f - F // 2, mask=high, other=0.0)
            low_half = low_half * tl.load(m_ptr + row, mask=high, other=0.0)
            low_half = low_half * tl.load(w_ptr + f - F // 2, mask=high, other=0.0)
            turned = tl.where(low, -high_half, low_half) * tl.load(c_ptr + t * F + f)
            tl.store(y_ptr + h * (T * F) + t * F + f, turned)

    return tile_scratchpad_argument_rotary_of_a_dram_tile


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(T, H, F, generator=g), "m": torch.randn(T, H, generator=g),
            "w": torch.randn(F, generator=g), "c": torch.randn(T, F, generator=g)}


def reference(inputs):
    x = inputs["x"].reshape(T, H, F) * inputs["m"].reshape(T, H, 1) * inputs["w"].reshape(1, 1, F)
    x = x.roll(F // 2, dims=2)
    x[:, :, :F // 2] *= -1
    return {"y": (x * inputs["c"].reshape(T, 1, F)).transpose(0, 1).contiguous()}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rotary_of_a_dram_tile", kernel=kernel,
    signature={"x_ptr": "*fp32", "m_ptr": "*fp32", "w_ptr": "*fp32", "c_ptr": "*fp32", "y_ptr": "*fp32",
               "T": "constexpr", "H": "constexpr", "F": "constexpr", "B": "constexpr"},
    constexprs={"T": T, "H": H, "F": F, "B": 128},
    args=[Arg("x", IN, "float32", (T, H, F)), Arg("m", IN, "float32", (T, H), SCRATCHPAD),
          Arg("w", IN, "float32", (F,)), Arg("c", IN, "float32", (T, F), SCRATCHPAD),
          Arg("y", OUT, "float32", (H, T, F))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-5, atol=1e-6,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.convert_layout": 1}},
)
