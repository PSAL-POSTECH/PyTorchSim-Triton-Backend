"""The sum over the lanes of x, in the scratchpad (Arg.memory), a block of its rows a trip of a loop: a lane's rows are
read where they lie in the slot. Breaks if a trip reads them from the slot's start, or copies them to a tile first."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, B = 256, 128, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_reduced_in_a_loop(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
        for row in range(0, R, B):
            r, c = row + tl.arange(0, B), tl.arange(0, C)
            x = tl.load(x_ptr + r[:, None] * C + c[None, :])
            tl.store(y_ptr + r, tl.sum(x, axis=1))

    return tile_scratchpad_argument_reduced_in_a_loop


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"].reshape(R, C).sum(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_reduced_in_a_loop", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "B": "constexpr"},
    constexprs={"R": R, "C": C, "B": B},
    args=[Arg("x", IN, "float32", (R, C), SCRATCHPAD), Arg("y", OUT, "float32", (R,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-4,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.distributed_reduction": 1, "affine.vector_load": 0}},
)
