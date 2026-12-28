"""x, in the scratchpad (Arg.memory), becomes x + x + y where it lies, y in DRAM. Breaks if the store clears or
overwrites x's slot before the sum has read it."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

R, C = 128, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_accumulated(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr):
        at = tl.arange(0, R)[:, None] * C + tl.arange(0, C)[None, :]
        x = tl.load(x_ptr + at)
        tl.store(x_ptr + at, x + x + tl.load(y_ptr + at))

    return tile_scratchpad_argument_accumulated


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, C, generator=g), "y": torch.randn(R, C, generator=g)}


def reference(inputs):
    return {"x": inputs["x"] + inputs["x"] + inputs["y"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_accumulated", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr"}, constexprs={"R": R, "C": C},
    args=[Arg("x", INOUT, "float32", (R, C), SCRATCHPAD), Arg("y", IN, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-4,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 1}},
)
