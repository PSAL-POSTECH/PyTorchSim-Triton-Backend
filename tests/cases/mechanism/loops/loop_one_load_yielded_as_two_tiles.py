"""One loaded tile is the next trip's value of two carried tiles: each keeps a buffer of its own. Breaks it: the
load made in both."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

B, TRIPS = 64, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_one_load_yielded_as_two_tiles_kernel(x_ptr, y_ptr, o_ptr, B: tl.constexpr, TRIPS: tl.constexpr):
        r = tl.arange(0, B)
        s = tl.zeros((B,), dtype=tl.float32)
        a = tl.load(x_ptr + r)
        b = tl.load(x_ptr + B + r)
        for i in range(TRIPS):
            s = s + a * b
            a = tl.load(y_ptr + i * B + r)
            b = a
        tl.store(o_ptr + r, s)

    return loop_one_load_yielded_as_two_tiles_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(8 * B, generator=g), "y": torch.randn(8 * B, generator=g)}


def reference(inputs):
    import torch
    x, y = inputs["x"].reshape(-1, B), inputs["y"].reshape(-1, B)
    s, a, b = torch.zeros(B), x[0], x[1]
    for i in range(TRIPS):
        s, a, b = s + a * b, y[i], y[i]
    return {"o": s}


SPEC = KernelSpec(
    name="loop_one_load_yielded_as_two_tiles_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "o_ptr": "*fp32", "B": "constexpr", "TRIPS": "constexpr"},
    constexprs={"B": B, "TRIPS": TRIPS},
    args=[Arg("x", IN, "float32", (8 * B,)), Arg("y", IN, "float32", (8 * B,)),
          Arg("o", OUT, "float32", (B,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    expect_ir={"passes/2-target-independent/07-bufferize.mlir": {"memref.alloc()": 3}},
)
