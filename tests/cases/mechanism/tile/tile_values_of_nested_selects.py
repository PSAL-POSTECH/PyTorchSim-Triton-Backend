"""Each of x's 4 rows times its number, 0 to 3, which the kernel makes of nested selects by comparisons of its own axis:
the inner ones, of 0 or 1, are no selects once simplified. Breaks if a range cut at one comparison takes another, which
changes inside it, as decided."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

R, C = 4, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_values_of_nested_selects(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr):
        r, c = tl.arange(0, R)[:, None], tl.arange(0, C)[None, :]
        low = tl.where(r < tl.full([1, 1], 1, tl.int64), tl.full([1, 1], 0, tl.int64), tl.full([1, 1], 1, tl.int64))
        high = tl.where(r < tl.full([1, 1], 3, tl.int64), tl.full([1, 1], 2, tl.int64), tl.full([1, 1], 3, tl.int64))
        row = tl.where(r < tl.full([1, 1], 2, tl.int64), low, high)
        x = tl.load(x_ptr + c + C * r)
        tl.store(y_ptr + c + C * r, x * row.to(tl.float32))

    return tile_values_of_nested_selects


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    import torch

    return {"y": inputs["x"].reshape(R, C) * torch.arange(4.0)[:, None]}


SPEC = KernelSpec(
    name="tile_values_of_nested_selects", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (R, C)), Arg("y", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
