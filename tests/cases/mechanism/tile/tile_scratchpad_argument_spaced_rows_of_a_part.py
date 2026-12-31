"""40 sums of 256 products in a block of 64, the 256 weights of a sum side by side in the scratchpad (Arg.memory), two
rows of it: the tile is written by one cross-lane move a row, each into a window that 40 of its 64 columns fill. Breaks
if the second move also writes the rows the first one filled."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, K, B = 40, 256, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_spaced_rows_of_a_part(x_ptr, w_ptr, y_ptr, N: tl.constexpr, K: tl.constexpr,
                                                       B: tl.constexpr):
        n, k = tl.arange(0, B)[:, None], tl.arange(0, K)[None, :]
        w = tl.load(w_ptr + n * K + k, mask=n < N, other=0.0)
        tl.store(y_ptr + n, tl.sum(tl.load(x_ptr + k) * w, 1)[:, None], mask=n < N)

    return tile_scratchpad_argument_spaced_rows_of_a_part


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {name: torch.randint(-8, 8, (n,), generator=g).float() for name, n in (("x", K), ("w", N * K))}


def reference(inputs):
    return {"y": inputs["w"].reshape(N, K) @ inputs["x"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_spaced_rows_of_a_part", kernel=kernel,
    signature={"x_ptr": "*fp32", "w_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr", "K": "constexpr",
               "B": "constexpr"},
    constexprs={"N": N, "K": K, "B": B},
    args=[Arg("x", IN, "float32", (K,), SCRATCHPAD), Arg("w", IN, "float32", (N * K,), SCRATCHPAD),
          Arg("y", OUT, "float32", (N,), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
