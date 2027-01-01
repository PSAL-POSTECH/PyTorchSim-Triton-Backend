"""The maxima of three of x's lines at every second line, two windows a step of the tile, both made before either is
stored between the other's lines of y; x and y in the scratchpad (Arg.memory). Breaks if the second is made in a buffer
and copied: the first store touches none of its rows."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

G, P, C = 4, 24, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_windows_side_by_side(x_ptr, y_ptr, G: tl.constexpr, P: tl.constexpr, C: tl.constexpr):
        g, c = tl.arange(0, G)[None, :, None], tl.arange(0, C)[:, None, None]
        at = tl.arange(0, 32)[None, None, :] * C + c
        inside = tl.arange(0, 32)[None, None, :] < P
        x_0 = tl.load(x_ptr + (g * 4 + 0) * P * C + at, mask=inside, other=0.0)
        x_1 = tl.load(x_ptr + (g * 4 + 1) * P * C + at, mask=inside, other=0.0)
        x_2 = tl.load(x_ptr + (g * 4 + 2) * P * C + at, mask=inside, other=0.0)
        x_3 = tl.load(x_ptr + (g * 4 + 3) * P * C + at, mask=inside, other=0.0)
        x_4 = tl.load(x_ptr + (g * 4 + 4) * P * C + at, mask=inside, other=0.0)
        first, second = tl.maximum(tl.maximum(x_0, x_1), x_2), tl.maximum(tl.maximum(x_2, x_3), x_4)
        tl.store(y_ptr + (g * 2 + 0) * P * C + at, first, mask=inside)
        tl.store(y_ptr + (g * 2 + 1) * P * C + at, second, mask=inside)

    return tile_scratchpad_argument_windows_side_by_side


def make_inputs(torch, seed=0):
    return {"x": torch.randn(4 * G + 1, P, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"].reshape(4 * G + 1, P, C).unfold(0, 3, 2).amax(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_windows_side_by_side", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "G": "constexpr", "P": "constexpr", "C": "constexpr"},
    constexprs={"G": G, "P": P, "C": C},
    args=[Arg("x", IN, "float32", (4 * G + 1, P, C), SCRATCHPAD), Arg("y", OUT, "float32", (2 * G, P, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 0, "memref.alloc": 0}},
)
