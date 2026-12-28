"""x and its transpose y are both in the scratchpad (Arg.memory), each with its own last dimension over the lanes: the
turn from one to the other is no DMA's, and stands in the IR as a convert_layout. Breaks if it is folded into the
access of x or of y, whose layout is the tensor's."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 128, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_turned(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr):
        r, c = tl.arange(0, R), tl.arange(0, C)
        x = tl.load(x_ptr + r[:, None] * C + c[None, :])
        tl.store(y_ptr + c[:, None] * R + r[None, :], tl.trans(x) * 2.0)

    return tile_scratchpad_argument_turned


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"].reshape(R, C).t() * 2.0}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_turned", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (R, C), SCRATCHPAD), Arg("y", OUT, "float32", (C, R), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {
        "pytorchsim.transfer": 0, "pytorchsim.convert_layout": 1}},
)
