"""256 rows of 96 in the scratchpad, whose slot has the 256 over the lanes, read as 32 rows of 768, as an attention of
fewer key than query heads reads its keys. Breaks if rows that the slot has in another order are not joined."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, K, B = 32, 768, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_of_columns_joined_in_rows(x_ptr, y_ptr, N: tl.constexpr, K: tl.constexpr,
                                                           B: tl.constexpr):
        k = tl.arange(0, B)[None, :]
        i = tl.arange(0, N)[:, None] * K + k
        tl.store(y_ptr + i, tl.load(x_ptr + i, mask=k < K) * 2.0, mask=k < K)

    return tile_scratchpad_argument_of_columns_joined_in_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(256, 96, generator=g)}


def reference(inputs):
    x = inputs["x"]
    return {"y": x.reshape(N, K) * 2}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_of_columns_joined_in_rows", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr", "K": "constexpr", "B": "constexpr"},
    constexprs={"N": N, "K": K, "B": B},
    args=[Arg("x", IN, "float32", (256, 96), SCRATCHPAD), Arg("y", OUT, "float32", (N, K))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
