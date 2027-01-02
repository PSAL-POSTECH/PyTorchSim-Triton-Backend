"""One arange is both the rows and the columns, the mask keeps the rows from N on, and a column less N wraps into a
table by its signed remainder. Breaks if the least value the mask leaves a row is taken for the column and the
subtraction is dropped from the remainder."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

N, W = 48, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ptr_modulo_of_a_column_a_mask_of_the_rows_does_not_keep_positive(x_ptr, y_ptr, N: tl.constexpr, W: tl.constexpr):
        r, c = tl.arange(0, W)[:, None], tl.arange(0, W)[None, :]
        v = tl.load(x_ptr + N + (c + (-N)) % N, mask=r >= N, other=0.0)
        tl.store(y_ptr + (r - N) * W + c, v, mask=r >= N)

    return ptr_modulo_of_a_column_a_mask_of_the_rows_does_not_keep_positive


def make_inputs(torch, seed=0):
    return {"x": torch.randn(2 * N, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    import torch

    at = N + torch.fmod(torch.arange(W) - N, N)
    return {"y": inputs["x"][at].repeat(W - N, 1)}


SPEC = KernelSpec(
    name="ptr_modulo_of_a_column_a_mask_of_the_rows_does_not_keep_positive", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr", "W": "constexpr"},
    constexprs={"N": N, "W": W},
    args=[Arg("x", IN, "float32", (2 * N,)), Arg("y", OUT, "float32", (W - N, W))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
