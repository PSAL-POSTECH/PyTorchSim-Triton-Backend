"""The first 8 elements of 300 rows stored one after another into one row of 2400 in the scratchpad: a lane round takes 16
of them, and the last 12. Breaks if a store that leaves only padding of its slot out is taken for one of a part."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, C, K, B = 300, 384, 8, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_short_rows_stored_flat(x_ptr, y_ptr, N: tl.constexpr, C: tl.constexpr,
                                                        K: tl.constexpr, B: tl.constexpr):
        r, k = tl.arange(0, B)[:, None], tl.arange(0, K)[None, :]
        x = tl.load(x_ptr + r * C + k, mask=r < N)
        tl.store(y_ptr + r * K + k, x + 1, mask=r < N)

    return tile_scratchpad_argument_short_rows_stored_flat


def make_inputs(torch, seed=0):
    return {"x": torch.randn((N, C), generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": (inputs["x"][:, :K] + 1).reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_short_rows_stored_flat", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr", "C": "constexpr", "K": "constexpr",
               "B": "constexpr"},
    constexprs={"N": N, "C": C, "K": K, "B": B},
    args=[Arg("x", IN, "float32", (N, C), SCRATCHPAD), Arg("y", OUT, "float32", (N * K,), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
