"""One arange is both the rows and the columns of a copy that keeps its first N rows and repeats the first columns past
the N-th. Breaks if the mask's bound on the rows is taken for the column and the modulo that wraps it is dropped."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

N, W = 48, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ptr_modulo_of_a_column_a_mask_of_the_rows_does_not_bound(x_ptr, y_ptr, N: tl.constexpr, W: tl.constexpr):
        r, c = tl.arange(0, W)[:, None], tl.arange(0, W)[None, :]
        v = tl.load(x_ptr + r * N + c % N, mask=r < N, other=0.0)
        tl.store(y_ptr + r * W + c, v, mask=r < N)

    return ptr_modulo_of_a_column_a_mask_of_the_rows_does_not_bound


def make_inputs(torch, seed=0):
    return {"x": torch.randn(N, N, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    x = inputs["x"]
    return {"y": x.repeat(1, 2)[:, :W]}


SPEC = KernelSpec(
    name="ptr_modulo_of_a_column_a_mask_of_the_rows_does_not_bound", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr", "W": "constexpr"},
    constexprs={"N": N, "W": W},
    args=[Arg("x", IN, "float32", (N, N)), Arg("y", OUT, "float32", (N, W))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
