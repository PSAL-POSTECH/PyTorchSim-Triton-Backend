"""Rows of x an index picks for each token and slot, weighed and summed over 6 slots in a tile of 8, as a mixture of
experts of no power of two puts its experts' outputs back: the slots' mask leaves the first rows of the one row axis.
Breaks if the rows are gathered by an index an element, or if a masked slot's row adds to the sum."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

T, K, B, D = 128, 6, 8, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def gather_rows_by_two_axes_of_a_masked_tile(x_ptr, i_ptr, g_ptr, y_ptr, T: tl.constexpr, K: tl.constexpr,
                                                 B: tl.constexpr, D: tl.constexpr):
        t, d, k = tl.arange(0, T)[:, None, None], tl.arange(0, D)[None, :, None], tl.arange(0, B)[None, None, :]
        row = tl.load(i_ptr + t * K + k, mask=k < K, other=0)
        x = tl.load(x_ptr + d + row * D, mask=k < K, other=0.0)
        total = tl.sum(x * tl.load(g_ptr + row, mask=k < K, other=0.0), 2)
        tl.store(y_ptr + tl.arange(0, T)[:, None] * D + tl.arange(0, D)[None, :], total)

    return gather_rows_by_two_axes_of_a_masked_tile


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(T * K, D, generator=g), "i": torch.randperm(T * K, generator=g),
            "g": torch.rand(T * K, generator=g)}


def reference(inputs):
    i = inputs["i"]
    return {"y": (inputs["x"][i] * inputs["g"][i][:, None]).view(T, K, D).sum(1)}


SPEC = KernelSpec(
    name="gather_rows_by_two_axes_of_a_masked_tile", kernel=kernel,
    signature={"x_ptr": "*fp32", "i_ptr": "*i64", "g_ptr": "*fp32", "y_ptr": "*fp32", "T": "constexpr",
               "K": "constexpr", "B": "constexpr", "D": "constexpr"},
    constexprs={"T": T, "K": K, "B": B, "D": D},
    args=[Arg("x", IN, "float32", (T * K, D)), Arg("i", IN, "int64", (T * K,)), Arg("g", IN, "float32", (T * K,)),
          Arg("y", OUT, "float32", (T, D))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-5, atol=1e-5,
    expect_ir={"2-target-independent.mlir": {"gather_dim": 1}},
)
