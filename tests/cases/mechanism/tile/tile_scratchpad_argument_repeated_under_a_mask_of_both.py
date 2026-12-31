"""x, 100 rows of 192 in DRAM, times m, one value a row in the scratchpad (Arg.memory), read as a tile of 128 x 256
whose mask bounds the rows and the columns both. Breaks if the value of a row is not read once: the slot is then
seen through a step of 0."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 100, 192


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_repeated_under_a_mask_of_both(x_ptr, m_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr,
                                                               BR: tl.constexpr, BC: tl.constexpr):
        r, c = tl.arange(0, BR)[:, None], tl.arange(0, BC)[None, :]
        mask = (r < R) & (c < C)
        m = tl.load(tl.broadcast_to(m_ptr + r, (BR, BC)), mask=mask, other=1.0)
        tl.store(y_ptr + r * C + c, tl.load(x_ptr + r * C + c, mask=mask, other=0.0) * m, mask=mask)

    return tile_scratchpad_argument_repeated_under_a_mask_of_both


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, C, generator=g), "m": torch.randn(R, generator=g)}


def reference(inputs):
    return {"y": inputs["x"].reshape(R, C) * inputs["m"].reshape(R, 1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_repeated_under_a_mask_of_both", kernel=kernel,
    signature={"x_ptr": "*fp32", "m_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr",
               "BR": "constexpr", "BC": "constexpr"},
    constexprs={"R": R, "C": C, "BR": 128, "BC": 256},
    args=[Arg("x", IN, "float32", (R, C)), Arg("m", IN, "float32", (R,), SCRATCHPAD),
          Arg("y", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
