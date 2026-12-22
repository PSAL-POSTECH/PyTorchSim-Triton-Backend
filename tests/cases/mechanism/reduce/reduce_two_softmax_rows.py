"""Two softmax rows of tiles that share nothing, each of 4 rows of 128 so their columns go on the lanes and fold: a
max, an exp of each element less it, a sum.

WHAT IT PINS. On the v6e's two XLUs the reduces take xlu0 and xlu1 in turn (both maxes on xlu0, both sums on xlu1),
each push closing its tile, and the second max is pushed ahead of the first max's pop although the first row's exp and
sum stand between them (tests/passes/mxu_schedule_cases.py checks the order); each row's result is unchanged.

WHAT WOULD BREAK IT. A fold left open, so the next push joins its tile (folds of different kinds, which the unit
refuses); a pop taken from the other unit; or the cross-lane ops held in the lowering's order.

torch equivalent: x.softmax denominator, exp(x - x.max(1)).sum(1), the same of y.
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, C = 4, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_two_softmax_rows_kernel(x_ptr, y_ptr, ox_ptr, oy_ptr, R: tl.constexpr, C: tl.constexpr):
        rr, rc = tl.arange(0, R), tl.arange(0, C)
        x = tl.load(x_ptr + rr[:, None] * C + rc[None, :])
        y = tl.load(y_ptr + rr[:, None] * C + rc[None, :])
        mx = tl.max(x, axis=1)
        sx = tl.sum(tl.exp(x - mx[:, None]), axis=1)
        my = tl.max(y, axis=1)
        sy = tl.sum(tl.exp(y - my[:, None]), axis=1)
        tl.store(ox_ptr + rr, sx)
        tl.store(oy_ptr + rr, sy)

    return reduce_two_softmax_rows_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, C, generator=g), "y": torch.randn(R, C, generator=g)}


def reference(inputs):
    x, y = inputs["x"], inputs["y"]
    return {"ox": (x - x.max(1, keepdim=True).values).exp().sum(1),
            "oy": (y - y.max(1, keepdim=True).values).exp().sum(1)}


SPEC = KernelSpec(
    name="reduce_two_softmax_rows_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "ox_ptr": "*fp32", "oy_ptr": "*fp32", "R": "constexpr",
               "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (R, C)), Arg("y", IN, "float32", (R, C)),
          Arg("ox", OUT, "float32", (R,)), Arg("oy", OUT, "float32", (R,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
    expect_ir={"08-transformed.mlir": {"pytorchsim.distributed_reduction": 4}},
)
