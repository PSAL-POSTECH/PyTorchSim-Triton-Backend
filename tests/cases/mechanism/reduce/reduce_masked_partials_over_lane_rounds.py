"""A masked sum of 1200 columns in a loop of 512-column chunks, over 8 rows: the column axis lies over the lanes as
[lane, lane round], so the fused mask's index is round * 128 + lane. Breaks if the two are taken row-major."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

X, B, N, C = 8, 512, 1536, 1200     # rows, chunk, columns, columns summed


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_masked_partials_over_lane_rounds_kernel(x_ptr, o_ptr, X: tl.constexpr, B: tl.constexpr,
                                                       N: tl.constexpr, C: tl.constexpr):
        rows = tl.arange(0, X)[:, None]
        base = tl.arange(0, B)[None, :]
        acc = tl.zeros([X, B], tl.float32)
        for k in range(0, N, B):
            c = k + base
            v = tl.load(x_ptr + rows * N + c, c < C, other=0.0)
            acc = tl.where(c < C, acc + (v + 1.0), acc)
        tl.store(o_ptr + tl.arange(0, X), tl.sum(acc, 1))

    return reduce_masked_partials_over_lane_rounds_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(X * N, generator=g, dtype=torch.float32)}


def reference(inputs):
    return {"o": (inputs["x"].reshape(X, N)[:, :C].double() + 1.0).sum(1).float()}


SPEC = KernelSpec(
    name="reduce_masked_partials_over_lane_rounds_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "X": "constexpr", "B": "constexpr", "N": "constexpr", "C": "constexpr"},
    constexprs={"X": X, "B": B, "N": N, "C": C},
    args=[Arg("x", IN, "float32", (X * N,)), Arg("o", OUT, "float32", (X,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-3,
)
