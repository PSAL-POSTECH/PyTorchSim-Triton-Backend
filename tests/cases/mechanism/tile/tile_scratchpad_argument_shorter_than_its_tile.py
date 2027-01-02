"""The first rows of x, in the scratchpad (Arg.memory), as many as a tensor says, by a tile of far more rows than x has.
Breaks if the tile is read whole and masked after: it runs past the slot, where the timing run has no memory."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, B, HELD = 8, 128, 4096, 5


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_shorter_than_its_tile(x_ptr, n_ptr, y_ptr, B: tl.constexpr, C: tl.constexpr):
        row, column = tl.arange(0, B)[:, None], tl.arange(0, C)[None, :]
        x = tl.load(x_ptr + row * C + column, mask=row < tl.load(n_ptr), other=0.0)
        tl.store(y_ptr + row * C + column, x)

    return tile_scratchpad_argument_shorter_than_its_tile


def make_inputs(torch, seed=0):
    x = torch.randn(R, C, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)
    return {"x": x, "n": torch.tensor([HELD], dtype=torch.int32)}


def reference(inputs):
    import torch
    y = torch.zeros(B, C, dtype=torch.bfloat16)
    y[:HELD] = inputs["x"][:HELD]
    return {"y": y}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_shorter_than_its_tile", kernel=kernel,
    signature={"x_ptr": "*bf16", "n_ptr": "*i32", "y_ptr": "*bf16", "B": "constexpr", "C": "constexpr"},
    constexprs={"B": B, "C": C},
    args=[Arg("x", IN, "bfloat16", (R, C), SCRATCHPAD), Arg("n", IN, "int32", (1,)), Arg("y", OUT, "bfloat16", (B, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
