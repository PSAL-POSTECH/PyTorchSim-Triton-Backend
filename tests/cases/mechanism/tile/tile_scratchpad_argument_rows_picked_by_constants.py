"""x, 4 rows of 512 in the scratchpad (Arg.memory), four lane rounds each, is read by row numbers the kernel computes
from its own axis: 0, 1, 2 and 3 by comparisons. Breaks if a row is not the one its number says."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 4, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_picked_by_constants(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr):
        r, c = tl.arange(0, R)[:, None], tl.arange(0, C)[None, :]
        low = tl.where(r < tl.full([1, 1], 1, tl.int64), tl.full([1, 1], 0, tl.int64), tl.full([1, 1], 1, tl.int64))
        high = tl.where(r < tl.full([1, 1], 3, tl.int64), tl.full([1, 1], 2, tl.int64), tl.full([1, 1], 3, tl.int64))
        row = tl.where(r < tl.full([1, 1], 2, tl.int64), low, high)
        tl.store(y_ptr + c + C * r, tl.load(x_ptr + c + C * row, None), None)

    return tile_scratchpad_argument_rows_picked_by_constants


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"].reshape(R, C)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_picked_by_constants", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (R, C), SCRATCHPAD), Arg("y", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
