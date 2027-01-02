"""4096 rows of 6 in the scratchpad, whose slot has the 6 over the first lanes, walked in one flat loop of 1024 elements
a tile. Breaks if a tile of more rows than lanes, or one off the first row, is refused."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, K, B = 4096, 6, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_of_short_rows_walked_flat(x_ptr, y_ptr,
                                                           N: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
        for b in range(0, N * K, B):
            i = b + tl.arange(0, B)
            tl.store(y_ptr + i, tl.load(x_ptr + i, mask=i < N * K) * 2.0, mask=i < N * K)

    return tile_scratchpad_argument_of_short_rows_walked_flat


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(N, K, generator=g)}


def reference(inputs):
    x = inputs["x"]
    return {"y": x.reshape(N * K) * 2}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_of_short_rows_walked_flat", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32",
               "N": "constexpr", "K": "constexpr", "B": "constexpr"},
    constexprs={"N": N, "K": K, "B": B},
    args=[Arg("x", IN, "float32", (N, K), SCRATCHPAD, assigned=True), Arg("y", OUT, "float32", (N * K,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
