"""The largest of each of 28 rows of 1024 columns in a tile of 32, the rows past 28 masked in the reduce's own body:
the columns fold over the lanes, eight lane rounds a lane, and a lane's vector walks the rows. Breaks if the row's
number in the mask counts the lane round, the reduce's loop, instead of the vector's own."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

R, C, B = 28, 1024, 32


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_rows_masked_beside_a_lane_fold(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
        r, c = tl.arange(0, B), tl.arange(0, C)
        live = r < R
        x = tl.load(x_ptr + r[:, None] * C + c[None, :], mask=live[:, None], other=0.0)
        y = tl.max(tl.where(live[:, None], x, float("-inf")), axis=1)
        tl.store(y_ptr + r, y, mask=live)

    return reduce_rows_masked_beside_a_lane_fold


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"].reshape(R, C).amax(1)}


SPEC = KernelSpec(
    name="reduce_rows_masked_beside_a_lane_fold", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "B": "constexpr"},
    constexprs={"R": R, "C": C, "B": B},
    args=[Arg("x", IN, "float32", (R, C)), Arg("y", OUT, "float32", (R,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
