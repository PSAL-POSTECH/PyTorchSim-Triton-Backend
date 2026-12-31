"""m, a bool for each of 10 rows of 2048, and x, one such row, both in the scratchpad (Arg.memory), 16 rows a tile: the
rows of x where m is not set. Breaks if what a tile that every lane holds has past the end of the tensor is counted as
elements of the slot."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, B = 10, 2048, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_masks_rows_past_its_end(m_ptr, x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr,
                                                      B: tl.constexpr):
        r, c = tl.arange(0, B)[:, None], tl.arange(0, C)[None, :]
        masked = tl.load(m_ptr.to(tl.pointer_type(tl.int8)) + r, mask=r < R) != 0
        x = tl.load(x_ptr + c).to(tl.float32)
        tl.store(y_ptr + r * C + c, tl.where(masked, 0.0, x).to(tl.bfloat16), mask=r < R)

    return tile_scratchpad_argument_masks_rows_past_its_end


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"m": torch.rand((R,), generator=g) < 0.5, "x": torch.randn((1, C), generator=g).bfloat16()}


def reference(inputs):
    return {"y": inputs["x"].expand(R, C).masked_fill(inputs["m"][:, None], 0.0)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_masks_rows_past_its_end", kernel=kernel,
    signature={"m_ptr": "*i1", "x_ptr": "*bf16", "y_ptr": "*bf16", "R": "constexpr", "C": "constexpr",
               "B": "constexpr"},
    constexprs={"R": R, "C": C, "B": B},
    args=[Arg("m", IN, "bool", (R,), SCRATCHPAD), Arg("x", IN, "bfloat16", (1, C), SCRATCHPAD),
          Arg("y", OUT, "bfloat16", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
