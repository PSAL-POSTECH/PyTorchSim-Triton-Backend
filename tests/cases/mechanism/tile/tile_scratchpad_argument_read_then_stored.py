"""x, in the scratchpad (Arg.memory), read, stored doubled where it was, and the value read before the store written
to y. Breaks if the read is a view of x's slot: y then holds the doubled x."""
from pytorchsim_triton_compiler.contract.kernel_spec import INOUT, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 128, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_read_then_stored(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr):
        at = tl.arange(0, R)[:, None] * C + tl.arange(0, C)[None, :]
        old = tl.load(x_ptr + at)
        tl.store(x_ptr + at, old * 2.0)
        tl.store(y_ptr + at, old)

    return tile_scratchpad_argument_read_then_stored


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"x": inputs["x"] * 2.0, "y": inputs["x"].clone()}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_read_then_stored", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr"}, constexprs={"R": R, "C": C},
    args=[Arg("x", INOUT, "float32", (R, C), SCRATCHPAD), Arg("y", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 1}},
)
