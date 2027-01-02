"""The sum over the height of x, [H, W, C] in the scratchpad (Arg.memory), where a lane holds the W first. Breaks if it
is taken with the H first, each lane gathering what it adds up by a stride, where one register adds to the next."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, W, C = 64, 32, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_reduced_over_height(x_ptr, y_ptr, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr):
        h, w, c = tl.arange(0, H), tl.arange(0, W), tl.arange(0, C)
        x = tl.load(x_ptr + (h[:, None, None] * W + w[None, :, None]) * C + c[None, None, :])
        tl.store(y_ptr + w[:, None] * C + c[None, :], tl.sum(x + x, axis=0))

    return tile_scratchpad_argument_reduced_over_height


def make_inputs(torch, seed=0):
    return {"x": torch.randint(-64, 65, (H * W, C), generator=torch.Generator().manual_seed(seed)).float()}


def reference(inputs):
    return {"y": 2 * inputs["x"].reshape(H, W, C).sum(0)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_reduced_over_height", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "H": "constexpr", "W": "constexpr", "C": "constexpr"},
    constexprs={"H": H, "W": W, "C": C},
    args=[Arg("x", IN, "float32", (H * W, C), SCRATCHPAD), Arg("y", OUT, "float32", (W, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"vector.reduction": 0}},
)
