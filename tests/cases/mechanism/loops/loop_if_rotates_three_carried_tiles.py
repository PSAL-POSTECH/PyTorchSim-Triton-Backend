"""One arm of a branch rotates three carried tiles as it changes them, the other hands them on, and the trip rotates
them again: every tile is in its place whichever arm ran. Breaks it: a tile settled for one arm, moved for the other."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

B, TRIPS = 64, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_if_rotates_three_carried_tiles_kernel(x_ptr, y_ptr, o_ptr, p_ptr, q_ptr,
                                                   B: tl.constexpr, TRIPS: tl.constexpr):
        r = tl.arange(0, B)
        b = tl.load(x_ptr + r)
        c = tl.load(y_ptr + r)
        a = b
        for i in range(TRIPS):
            a = b + 1.0
            b = a
            if i % 2 == 1:
                a, b, c = 0.0 - b, 0.0 - c, 0.0 - a
            a, b, c = c, a, b
        tl.store(o_ptr + r, a)
        tl.store(p_ptr + r, b)
        tl.store(q_ptr + r, c)

    return loop_if_rotates_three_carried_tiles_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(8 * B, generator=g), "y": torch.randn(8 * B, generator=g)}


def reference(inputs):
    import torch
    x, y = inputs["x"].reshape(-1, B), inputs["y"].reshape(-1, B)
    a, b, c = x[0], x[0], y[0]
    for i in range(TRIPS):
        a = b = b + 1.0
        if i % 2 == 1:
            a, b, c = -b, -c, -a
        a, b, c = c, a, b
    return {"o": a, "p": b, "q": c}


SPEC = KernelSpec(
    name="loop_if_rotates_three_carried_tiles_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "o_ptr": "*fp32", "p_ptr": "*fp32", "q_ptr": "*fp32",
               "B": "constexpr", "TRIPS": "constexpr"},
    constexprs={"B": B, "TRIPS": TRIPS},
    args=[Arg("x", IN, "float32", (8 * B,)), Arg("y", IN, "float32", (8 * B,)),
          Arg("o", OUT, "float32", (B,)), Arg("p", OUT, "float32", (B,)), Arg("q", OUT, "float32", (B,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    expect_ir={"passes/2-target-independent/07-bufferize.mlir": {"memref.alloc()": 3}},
)
