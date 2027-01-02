"""m, a bool for each of 8 rows of 2048, and x, one such row, both in the scratchpad (Arg.memory): the rows of x where m
is not set. Breaks if a tile that every lane holds and that starts at the slot's first element is taken for one whose
start is known at run time only."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 8, 2048


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_masks_whole_rows(m_ptr, x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr):
        r, c = tl.arange(0, R)[:, None], tl.arange(0, C)[None, :]
        masked = tl.load(m_ptr.to(tl.pointer_type(tl.int8)) + r) != 0
        x = tl.load(x_ptr + c).to(tl.float32)
        tl.store(y_ptr + r * C + c, tl.where(masked, 0.0, x).to(tl.bfloat16))

    return tile_scratchpad_argument_masks_whole_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"m": torch.rand((R,), generator=g) < 0.5, "x": torch.randn((1, C), generator=g).bfloat16()}


def reference(inputs):
    return {"y": inputs["x"].expand(R, C).masked_fill(inputs["m"][:, None], 0.0)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_masks_whole_rows", kernel=kernel,
    signature={"m_ptr": "*i1", "x_ptr": "*bf16", "y_ptr": "*bf16", "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("m", IN, "bool", (R,), SCRATCHPAD), Arg("x", IN, "bfloat16", (1, C), SCRATCHPAD),
          Arg("y", OUT, "bfloat16", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
