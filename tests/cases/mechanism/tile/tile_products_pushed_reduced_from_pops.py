"""q * k summed over their last dimension, 128 long and over the lanes, for every row of q and of k. Breaks if the
products are stored for the transposition to load, if its result is stored for the sums to load, or if a sum takes
another row's products."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

R, C, K = 8, 1024, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_products_pushed_reduced_from_pops(q_ptr, k_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr,
                                               K: tl.constexpr):
        r, c, k = tl.arange(0, R), tl.arange(0, C), tl.arange(0, K)
        q = tl.load(q_ptr + r[:, None] * K + k[None, :])
        keys = tl.load(k_ptr + c[:, None] * K + k[None, :])
        tl.store(y_ptr + r[:, None] * C + c[None, :], tl.sum(q[:, None, :] * keys[None, :, :], axis=2))

    return tile_products_pushed_reduced_from_pops


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"q": torch.randn(R, K, generator=g), "k": torch.randn(C, K, generator=g)}


def reference(inputs):
    return {"y": inputs["q"] @ inputs["k"].T}


SPEC = KernelSpec(
    name="tile_products_pushed_reduced_from_pops", kernel=kernel,
    signature={"q_ptr": "*fp32", "k_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr",
               "K": "constexpr"},
    constexprs={"R": R, "C": C, "K": K},
    args=[Arg("q", IN, "float32", (R, K)), Arg("k", IN, "float32", (C, K)), Arg("y", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-3,
    expect_ir={
        "passes/3-target-specific/03-tpu-legalize-vectors.mlir": {"pytorchsim.convert_layout": 1, "memref.alloc": 5},
        "passes/3-target-specific/04-tpu-lower-convert-layout.mlir": {
            "pytorchsim.convert_layout": 0, "memref.alloc": 3, "vector.transfer_read": 0, "vector.transfer_write": 0}},
)
