"""The sum over the lanes of the first half of each group's rows of x, in the scratchpad (Arg.memory): a lane's rows of
the tile lie apart in the slot. Breaks if they are read as one run from the first."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, B = 256, 128, 32


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_reduced_rows_apart(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
        g, r, c = tl.arange(0, R // B), tl.arange(0, B // 2), tl.arange(0, C)
        x = tl.load(x_ptr + (g[:, None, None] * B + r[None, :, None]) * C + c[None, None, :])
        tl.store(y_ptr + g[:, None] * (B // 2) + r[None, :], tl.sum(x, axis=2))

    return tile_scratchpad_argument_reduced_rows_apart


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"].reshape(R // B, B, C)[:, : B // 2].sum(-1).reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_reduced_rows_apart", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "B": "constexpr"},
    constexprs={"R": R, "C": C, "B": B},
    args=[Arg("x", IN, "float32", (R, C), SCRATCHPAD), Arg("y", OUT, "float32", (R // 2,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-4,
)
