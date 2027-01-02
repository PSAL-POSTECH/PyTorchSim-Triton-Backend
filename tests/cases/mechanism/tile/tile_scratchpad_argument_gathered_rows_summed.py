"""Rows of a table in the scratchpad (Arg.memory) taken eight at a time at an index and summed, into the scratchpad.
Breaks if the sum turns the rows over the lanes and back, where the slots have the columns there."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, R, K, C = 256, 128, 8, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_gathered_rows_summed(i_ptr, x_ptr, y_ptr, C: tl.constexpr, R: tl.constexpr,
                                                      K: tl.constexpr):
        row = tl.arange(0, R)[:, None, None]
        column = tl.arange(0, C)[None, :, None]
        i = tl.load(i_ptr + row * K + tl.arange(0, K)[None, None, :])
        total = tl.sum(tl.load(x_ptr + i * C + column), 2)
        tl.store(y_ptr + tl.arange(0, R)[:, None] * C + tl.arange(0, C)[None, :], total)

    return tile_scratchpad_argument_gathered_rows_summed


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"i": torch.randint(0, N, (R * K,), generator=g), "x": torch.randn(N, C, generator=g), "y": torch.zeros(R, C)}


def reference(inputs):
    return {"y": inputs["x"][inputs["i"]].reshape(R, K, C).sum(1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_gathered_rows_summed", kernel=kernel,
    signature={"i_ptr": "*i64", "x_ptr": "*fp32", "y_ptr": "*fp32", "C": "constexpr", "R": "constexpr",
               "K": "constexpr"},
    constexprs={"C": C, "R": R, "K": K},
    args=[Arg("i", IN, "int64", (R * K,)), Arg("x", IN, "float32", (N, C), SCRATCHPAD),
          Arg("y", OUT, "float32", (R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-5, atol=1e-5,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.gather": 1, "pytorchsim.convert_layout": 0}},
)
