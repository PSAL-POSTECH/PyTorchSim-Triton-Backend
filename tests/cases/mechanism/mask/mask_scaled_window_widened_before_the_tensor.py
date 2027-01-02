"""The corner tap of a 3 x 3 pool, stride 2 and pad 1, its bounds compared in int64 as Inductor writes them: each of the
first row and column starts before x. Breaks if `2 * i - 1 >= 0` is no bound on i once it is widened."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

C, H, W = 16, 64, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_scaled_window_widened_before_the_tensor(x_ptr, y_ptr, H: tl.constexpr, W: tl.constexpr):
        c = tl.arange(0, 16)[:, None, None]
        i, j = tl.arange(0, 32)[None, :, None], tl.arange(0, 32)[None, None, :]
        row, col = (2 * i - 1).to(tl.int64), (2 * j - 1).to(tl.int64)
        inside = ((row >= 0) & (row < H)) & ((col >= 0) & (col < W))
        x = tl.load(x_ptr - (W + 1) + 2 * j + 2 * W * i + H * W * c, mask=inside, other=-1.0)
        tl.store(y_ptr + j + 32 * i + 1024 * c, x)

    return mask_scaled_window_widened_before_the_tensor


def make_inputs(torch, seed=0):
    return {"x": torch.randn(C, H, W, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    import torch
    return {"y": torch.nn.functional.pad(inputs["x"], (1, 0, 1, 0), value=-1.0)[:, :H:2, :W:2]}


SPEC = KernelSpec(
    name="mask_scaled_window_widened_before_the_tensor", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "H": "constexpr", "W": "constexpr"}, constexprs={"H": H, "W": W},
    args=[Arg("x", IN, "float32", (C, H, W)), Arg("y", OUT, "float32", (C, 32, 32))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
