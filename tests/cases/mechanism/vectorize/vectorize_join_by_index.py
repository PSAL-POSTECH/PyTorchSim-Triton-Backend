"""Columns of a, then columns of b, chosen by the column's index, as Inductor joins tensors. Breaks if both sides and
the choice are computed for every column, or a part takes the other's side or counts its columns from its own first."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

A, R, C = 128, 256, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def vectorize_join_by_index(a_ptr, b_ptr, y_ptr, A: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
        row, column = tl.arange(0, R)[:, None], tl.arange(0, C)[None, :]
        a = tl.load(a_ptr + row * A + column, mask=column < A, other=0.0)
        b = tl.load(b_ptr + row * (C - A) + (column - A), mask=column >= A, other=0.0)
        tl.store(y_ptr + row * C + column, tl.where(column < A, tl.exp(a), b + column))

    return vectorize_join_by_index


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(R, A, generator=g), "b": torch.randn(R, C - A, generator=g)}


def reference(inputs):
    import torch
    return {"y": torch.cat([inputs["a"].exp(), inputs["b"] + torch.arange(A, C)], 1)}


SPEC = KernelSpec(
    name="vectorize_join_by_index", kernel=kernel,
    signature={"a_ptr": "*fp32", "b_ptr": "*fp32", "y_ptr": "*fp32", "A": "constexpr", "R": "constexpr",
               "C": "constexpr"},
    constexprs={"A": A, "R": R, "C": C},
    args=[Arg("a", IN, "float32", (R, A)), Arg("b", IN, "float32", (R, C - A)), Arg("y", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-4,
    expect_ir={"2-target-independent.mlir": {"arith.select": 0}},
)
