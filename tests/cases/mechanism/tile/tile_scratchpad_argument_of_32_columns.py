"""256 rows of 32 columns scaled from one scratchpad slot into another: a slot of a quarter as many columns as the lanes
has its rows over them, as XLA lays f32[1024,32] out {0,1}. Breaks if the columns ride 32 of the lanes."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, N = 256, 32


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_of_32_columns(x_ptr, y_ptr, M: tl.constexpr, N: tl.constexpr):
        at = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
        tl.store(y_ptr + at, tl.load(x_ptr + at) * 2.0)

    return tile_scratchpad_argument_of_32_columns


def make_inputs(torch, seed=0):
    return {"x": torch.randn(M, N, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"] * 2.0}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_of_32_columns", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "M": "constexpr", "N": "constexpr"},
    constexprs={"M": M, "N": N},
    args=[Arg("x", IN, "float32", (M, N), SCRATCHPAD), Arg("y", OUT, "float32", (M, N), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
    expect_ir={"2-target-independent.mlir": {"memref<32x256xf32": 0}},
)
