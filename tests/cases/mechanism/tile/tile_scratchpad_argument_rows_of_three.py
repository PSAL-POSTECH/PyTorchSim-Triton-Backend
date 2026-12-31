"""x, 16 by 32 rows of 3 in the scratchpad (Arg.memory), whose heads lie over the lanes, copied to rows of 64 of y by a
tile of 4 columns under a mask of 3 on both sides. Breaks if the read's mask goes, since the store has it too: the
fourth column is then the next row's first, in another lane."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

T, H, C, W = 16, 32, 3, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_of_three(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, W: tl.constexpr):
        row, column = tl.arange(0, R)[:, None], tl.arange(0, 4)[None, :]
        tl.store(y_ptr + row * W + column, tl.load(x_ptr + row * C + column, mask=column < C), mask=column < C)

    return tile_scratchpad_argument_rows_of_three


def make_inputs(torch, seed=0):
    return {"x": torch.randn(T, H, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    import torch
    y = torch.zeros(T * H, W)
    y[:, :C] = inputs["x"].reshape(T * H, C)
    return {"y": y}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_of_three", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "W": "constexpr"},
    constexprs={"R": T * H, "C": C, "W": W},
    args=[Arg("x", IN, "float32", (T, H, C), SCRATCHPAD), Arg("y", OUT, "float32", (T * H, W))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
