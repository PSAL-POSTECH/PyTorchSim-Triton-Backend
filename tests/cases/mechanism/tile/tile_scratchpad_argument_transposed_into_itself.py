"""x, a square in the scratchpad (Arg.memory), transposed where it lies. Breaks if the read is a view of x's slot
while the turn writes that slot: elements are then read after they were overwritten."""
from pytorchsim_triton_compiler.contract.kernel_spec import INOUT, SCRATCHPAD, Arg, KernelSpec

N = 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_transposed_into_itself(x_ptr, N: tl.constexpr):
        r = tl.arange(0, N)
        at = r[:, None] * N + r[None, :]
        tl.store(x_ptr + at, tl.trans(tl.load(x_ptr + at)))

    return tile_scratchpad_argument_transposed_into_itself


def make_inputs(torch, seed=0):
    return {"x": torch.randn(N, N, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"x": inputs["x"].t().contiguous()}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_transposed_into_itself", kernel=kernel,
    signature={"x_ptr": "*fp32", "N": "constexpr"}, constexprs={"N": N},
    args=[Arg("x", INOUT, "float32", (N, N), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 0}},
)
