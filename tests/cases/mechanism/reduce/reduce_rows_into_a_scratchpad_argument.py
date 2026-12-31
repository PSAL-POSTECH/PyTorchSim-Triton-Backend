"""Each row's sum of squares of x, H heads of T rows by C in DRAM, stored row by row, every head of one after another,
in y, one dimension in the scratchpad (Arg.memory). The sums are folded where y holds them. Breaks if they are folded
in one lane and carried over the lanes after."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

T, H, C = 256, 32, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_rows_into_a_scratchpad_argument(x_ptr, y_ptr, T: tl.constexpr, H: tl.constexpr, C: tl.constexpr,
                                               B: tl.constexpr):
        h, c = tl.arange(0, H)[None, :, None], tl.arange(0, C)[None, None, :]
        for t0 in range(0, T, B):
            t = t0 + tl.arange(0, B)[:, None, None]
            x = tl.load(x_ptr + h * (T * C) + t * C + c)
            tl.store(y_ptr + (t0 + tl.arange(0, B))[:, None] * H + tl.arange(0, H)[None, :], tl.sum(x * x, axis=2))

    return reduce_rows_into_a_scratchpad_argument


def make_inputs(torch, seed=0):
    return {"x": torch.randn(H, T, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": (inputs["x"] ** 2).sum(2).t().reshape(-1)}


SPEC = KernelSpec(
    name="reduce_rows_into_a_scratchpad_argument", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "T": "constexpr", "H": "constexpr", "C": "constexpr",
               "B": "constexpr"},
    constexprs={"T": T, "H": H, "C": C, "B": 128},
    args=[Arg("x", IN, "float32", (H, T, C)), Arg("y", OUT, "float32", (T * H,), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-5, atol=1e-5,
    expect_ir={"3-target-specific.mlir": {"vector.transfer_write": 0}},
)
