"""x copied into y, both in the scratchpad (Arg.memory), as a KV cache's index_copy is when both are on chip. Breaks if
the load's tile counts as written into y by the load itself, or the store keeps the tile the load turned into a view:
the copy is then lost."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 1024, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_copied(x_ptr, y_ptr, N: tl.constexpr):
        at = tl.arange(0, N)
        tl.store(y_ptr + at, tl.load(x_ptr + at))

    return tile_scratchpad_argument_copied


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)}


def reference(inputs):
    return {"y": inputs["x"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_copied", kernel=kernel,
    signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "N": "constexpr"}, constexprs={"N": R * C},
    args=[Arg("x", IN, "bfloat16", (R, C), SCRATCHPAD), Arg("y", OUT, "bfloat16", (R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 0}},
)
