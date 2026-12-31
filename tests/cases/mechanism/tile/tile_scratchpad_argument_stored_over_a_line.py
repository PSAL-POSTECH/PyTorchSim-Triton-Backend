"""Two tiles of two of y's lines, the second on the last line of the first; the second is made before the first, both
before either is stored; x and y in the scratchpad (Arg.memory). Breaks if both are made in place: the first, made
last, then holds the line they share."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

G, P, C = 4, 24, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_stored_over_a_line(x_ptr, y_ptr, G: tl.constexpr, P: tl.constexpr, C: tl.constexpr):
        g, j, c = tl.arange(0, G)[None, :, None, None], tl.arange(0, 2)[None, None, :, None], tl.arange(0, C)
        at = tl.arange(0, 32)[None, None, None, :] * C + c[:, None, None, None]
        inside = tl.arange(0, 32)[None, None, None, :] < P
        x = tl.load(x_ptr + (g * 2 + j) * P * C + at, mask=inside, other=0.0)
        second = x * 2.0
        first = second + x
        tl.store(y_ptr + (g * 3 + j) * P * C + at, first, mask=inside)
        tl.store(y_ptr + (g * 3 + 1 + j) * P * C + at, second, mask=inside)

    return tile_scratchpad_argument_stored_over_a_line


def make_inputs(torch, seed=0):
    return {"x": torch.randn(2 * G, P, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    x = inputs["x"].reshape(G, 2, P, C)
    y = x.new_empty(G, 3, P, C)
    y[:, :2], y[:, 1:] = x * 2.0 + x, x * 2.0
    return {"y": y.reshape(3 * G, P, C)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_stored_over_a_line", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "G": "constexpr", "P": "constexpr", "C": "constexpr"},
    constexprs={"G": G, "P": P, "C": C},
    args=[Arg("x", IN, "float32", (2 * G, P, C), SCRATCHPAD), Arg("y", OUT, "float32", (3 * G, P, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
