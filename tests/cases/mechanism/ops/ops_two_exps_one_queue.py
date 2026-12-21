"""Two exps of tiles that share nothing, each of 4 rows of 64, one register group, so the lowering gives
each exp a loop of one trip.

WHAT IT PINS. The loops of one trip are opened and the second exp's push goes ahead of the first exp's pop, so the
EUP's latency is waited once; each exp's own result is unchanged.

WHAT WOULD BREAK IT. Every EUP op held in the lowering's order, or kept in its loop; or a pop moved ahead of another
pop or of its own push, which would hand it the other exp's result. (A store between the exps is a DMA, which the
second push moves past: it touches neither the DMA's tile nor DRAM.)

torch equivalent: x.exp(), y.exp().
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, C = 4, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_two_exps_one_queue_kernel(x_ptr, y_ptr, ox_ptr, oy_ptr, R: tl.constexpr, C: tl.constexpr):
        rr, rc = tl.arange(0, R), tl.arange(0, C)
        x = tl.load(x_ptr + rr[:, None] * C + rc[None, :])
        y = tl.load(y_ptr + rr[:, None] * C + rc[None, :])
        ex = tl.exp(x)
        ey = tl.exp(y)
        tl.store(ox_ptr + rr[:, None] * C + rc[None, :], ex)
        tl.store(oy_ptr + rr[:, None] * C + rc[None, :], ey)

    return ops_two_exps_one_queue_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, C, generator=g), "y": torch.randn(R, C, generator=g)}


def reference(inputs):
    return {"ox": inputs["x"].exp(), "oy": inputs["y"].exp()}


SPEC = KernelSpec(
    name="ops_two_exps_one_queue_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "ox_ptr": "*fp32", "oy_ptr": "*fp32", "R": "constexpr",
               "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (R, C)), Arg("y", IN, "float32", (R, C)), Arg("ox", OUT, "float32", (R, C)),
          Arg("oy", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
)
