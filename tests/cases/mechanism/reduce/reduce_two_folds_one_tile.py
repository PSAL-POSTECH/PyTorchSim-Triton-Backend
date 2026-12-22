"""Two row sums of tiles that share nothing, each of 4 rows of 128 so their columns go on the lanes and fold.

WHAT IT PINS. The second sum's push goes ahead of the first sum's pop, so the cross-lane latency is waited once (on
the v6e each sum on its own XLU, xlu0 and xlu1); each sum's own result is unchanged.

WHAT WOULD BREAK IT. Every cross-lane op held in the lowering's order; or a push let in between a tile's pops, or
two folds of different kinds put in one tile, which the unit refuses.

torch equivalent: x.sum(1), y.sum(1).
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, C = 4, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_two_folds_one_tile_kernel(x_ptr, y_ptr, ox_ptr, oy_ptr, R: tl.constexpr, C: tl.constexpr):
        rr, rc = tl.arange(0, R), tl.arange(0, C)
        x = tl.load(x_ptr + rr[:, None] * C + rc[None, :])
        y = tl.load(y_ptr + rr[:, None] * C + rc[None, :])
        sx = tl.sum(x, axis=1)
        sy = tl.sum(y, axis=1)
        tl.store(ox_ptr + rr, sx)
        tl.store(oy_ptr + rr, sy)

    return reduce_two_folds_one_tile_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, C, generator=g), "y": torch.randn(R, C, generator=g)}


def reference(inputs):
    return {"ox": inputs["x"].sum(1), "oy": inputs["y"].sum(1)}


SPEC = KernelSpec(
    name="reduce_two_folds_one_tile_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "ox_ptr": "*fp32", "oy_ptr": "*fp32", "R": "constexpr",
               "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (R, C)), Arg("y", IN, "float32", (R, C)), Arg("ox", OUT, "float32", (R,)),
          Arg("oy", OUT, "float32", (R,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
    expect_ir={"08-transformed.mlir": {"pytorchsim.distributed_reduction": 2}},
)
