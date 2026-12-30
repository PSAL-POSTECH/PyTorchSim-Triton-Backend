"""Four softmax steps of tiles that share nothing, each of 512 rows of 128 whose columns the kernel lays on the lanes:
a max, an exp of each element less it, a sum, each reduce folded across the lanes in more than one pop.

WHAT IT PINS. A fold's result a register group cannot hold is popped in turns, and the next fold on its XLU is pushed
before the first of them or after the last, never between: the unit drops what a result has left when a push comes
(examples/tpu/xlu.hpp).

WHAT WOULD BREAK IT. The next fold's pushes placed by their own readiness among the pops of the result before: a later
pop finds nothing (gem5 stops on `xlu pop: 64 elements asked, 0 left`) or reads another fold's result.

torch equivalent: x.softmax denominator, exp(x - x.max(1)).sum(1), of each tile.
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N, R, C = 4, 512, 128


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def reduce_softmax_many_rows_on_lanes_kernel(x_ptr, o_ptr, N: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
        rr, rc = tl.arange(0, R), tl.arange(0, C)
        xs = ()
        for i in tl.static_range(N):
            xs = xs + (tl.load(x_ptr + i * R * C + rr[:, None] * C + rc[None, :]),)
        for i in tl.static_range(N):
            m = tl.max(layout_constraint(xs[i], lane_layout((1, 0))), axis=1)
            p = tl.exp(xs[i] - m[:, None])
            tl.store(o_ptr + i * R + rr, tl.sum(layout_constraint(p, lane_layout((1, 0))), axis=1))

    return reduce_softmax_many_rows_on_lanes_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(N, R, C, generator=g)}


def reference(inputs):
    x = inputs["x"]
    return {"o": (x - x.max(2, keepdim=True).values).exp().sum(2)}


SPEC = KernelSpec(
    name="reduce_softmax_many_rows_on_lanes_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "N": "constexpr", "R": "constexpr", "C": "constexpr"},
    constexprs={"N": N, "R": R, "C": C},
    args=[Arg("x", IN, "float32", (N, R, C)), Arg("o", OUT, "float32", (N, R))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.distributed_reduction": 4, "pytorchsim.convert_layout": 8}},
)
