"""A `while` that swaps two carried tiles: one of them is kept aside while the other is written. Breaks it: an
exchange in two copies, which leaves one value in both."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

B, TRIPS = 64, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_while_swaps_two_carried_tiles_kernel(x_ptr, y_ptr, o_ptr, trips, B: tl.constexpr):
        r = tl.arange(0, B)
        s = tl.zeros((B,), dtype=tl.float32)
        a = tl.load(x_ptr + r)
        b = tl.load(y_ptr + r)
        i = 0
        while i < trips:
            s = s * 0.5 + a
            a, b = b, a
            i += 1
        tl.store(o_ptr + r, s)

    return loop_while_swaps_two_carried_tiles_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(8 * B, generator=g), "y": torch.randn(8 * B, generator=g)}


def reference(inputs):
    import torch
    x, y = inputs["x"].reshape(-1, B), inputs["y"].reshape(-1, B)
    s, a, b = torch.zeros(B), x[0], y[0]
    for _ in range(TRIPS):
        s, a, b = s * 0.5 + a, b, a
    return {"o": s}


SPEC = KernelSpec(
    name="loop_while_swaps_two_carried_tiles_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "o_ptr": "*fp32", "trips": "i32", "B": "constexpr"},
    constexprs={"B": B},
    args=[Arg("x", IN, "float32", (8 * B,)), Arg("y", IN, "float32", (8 * B,)),
          Arg("o", OUT, "float32", (B,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    expect_ir={"passes/2-target-independent/07-bufferize.mlir": {"memref.alloc()": 4}},
    extra={"scalar_args": [("trips", "int32_t")], "scalar_values": {"trips": TRIPS}},
)
