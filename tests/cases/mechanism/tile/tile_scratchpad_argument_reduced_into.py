"""x summed over its last dimension, 128 long and over the lanes, into the scratchpad argument y, whose 1024 columns
are, 7 rows of a tile of 8 a trip. Breaks if the sums are collected in one lane and spread again, or if the eighth row
is written over the first of the trip before."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

T, R, C, K, ROWS = 2, 7, 1024, 128, 8


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_reduced_into(x_ptr, y_ptr, T: tl.constexpr, R: tl.constexpr, C: tl.constexpr,
                                              K: tl.constexpr, ROWS: tl.constexpr):
        r, c, k = tl.arange(0, ROWS), tl.arange(0, C), tl.arange(0, K)
        for t in range(T):
            row = ((T - 1 - t) * R + r) * C
            x = tl.load(x_ptr + (row[:, None, None] + c[None, :, None]) * K + k[None, None, :],
                        mask=r[:, None, None] < R, other=0.0)
            tl.store(y_ptr + row[:, None] + c[None, :], tl.sum(x, axis=2), mask=r[:, None] < R)

    return tile_scratchpad_argument_reduced_into


def make_inputs(torch, seed=0):
    return {"x": torch.randn(T * R, C, K, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"].reshape(T * R, C, K).sum(2)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_reduced_into", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "T": "constexpr", "R": "constexpr", "C": "constexpr",
               "K": "constexpr", "ROWS": "constexpr"},
    constexprs={"T": T, "R": R, "C": C, "K": K, "ROWS": ROWS},
    args=[Arg("x", IN, "float32", (T * R, C, K)), Arg("y", OUT, "float32", (T * R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-4,
    expect_ir={
        "2-target-independent.mlir": {
            "pytorchsim.distributed_reduction": 1, "affine.vector_load": 0},
        "passes/3-target-specific/01-tpu-lower-distributed-reduction.mlir": {
            "pytorchsim.convert_layout": 1, "pytorchsim_tpu.xlu.push_reduce": 0}},
)
