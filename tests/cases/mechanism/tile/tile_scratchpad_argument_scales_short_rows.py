"""x, 8 heads of 32 rows of 32, times s, one value a row, where m is on, all in the scratchpad (Arg.memory) and taken
whole by one tile, as a softmax over short rows is. Breaks if a tile of two lane rounds that goes to every lane is
taken from its slot only where a loop gives it its first element."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, R, C = 8, 32, 32


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_scales_short_rows(x_ptr, s_ptr, m_ptr, y_ptr, N: tl.constexpr, C: tl.constexpr):
        row, column = tl.arange(0, N)[:, None], tl.arange(0, C)[None, :]
        x = tl.load(x_ptr + row * C + column).to(tl.float32)
        on = tl.load(m_ptr + row) != 0
        tl.store(y_ptr + row * C + column, tl.where(on, x * tl.load(s_ptr + row), x).to(tl.bfloat16))

    return tile_scratchpad_argument_scales_short_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H, R, C, generator=g).to(torch.bfloat16), "s": torch.randn(H * R, generator=g),
            "m": torch.randint(0, 2, (H * R,), generator=g).to(torch.bool)}


def reference(inputs):
    x = inputs["x"].float()
    y = x.where(~inputs["m"].reshape(H, R, 1), x * inputs["s"].reshape(H, R, 1))
    return {"y": y.to(inputs["x"].dtype)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_scales_short_rows", kernel=kernel,
    signature={"x_ptr": "*bf16", "s_ptr": "*fp32", "m_ptr": "*i1", "y_ptr": "*bf16", "N": "constexpr",
               "C": "constexpr"},
    constexprs={"N": H * R, "C": C},
    args=[Arg("x", IN, "bfloat16", (H, R, C), SCRATCHPAD), Arg("s", IN, "float32", (H * R,), SCRATCHPAD),
          Arg("m", IN, "bool", (H * R,), SCRATCHPAD), Arg("y", OUT, "bfloat16", (H, R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
