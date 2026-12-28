"""One arm of a branch makes a tile in a loop that reads nothing of it from before: what the loop starts from is a
poison, and still both arms leave the tile in one buffer. Breaks it: a buffer for each op that takes the poison."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

B, TRIPS, G = 64, 4, 2


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_in_one_arm_makes_a_yielded_tile_anew_kernel(x_ptr, y_ptr, o_ptr, B: tl.constexpr, TRIPS: tl.constexpr):
        pid = tl.program_id(0)
        r = tl.arange(0, B)
        a = tl.load(x_ptr + pid * B + r)
        b = tl.load(y_ptr + pid * B + r)
        c = tl.zeros((B,), dtype=tl.float32)
        if pid == 0:
            c = b * 0.5 + 1.0
        else:
            for i in range(TRIPS):
                c = a - b
                a = a + c * 0.5
                c = c * 0.25
            a = a + c
        tl.store(o_ptr + pid * B + r, a - c)

    return loop_in_one_arm_makes_a_yielded_tile_anew_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(G * B, generator=g), "y": torch.randn(G * B, generator=g)}


def reference(inputs):
    import torch
    (a, a1), (b, b1) = inputs["x"].reshape(G, B), inputs["y"].reshape(G, B)
    for _ in range(TRIPS):
        c = a1 - b1
        a1, c = a1 + c * 0.5, c * 0.25
    return {"o": torch.cat([a - (b * 0.5 + 1.0), a1 + c - c])}


SPEC = KernelSpec(
    name="loop_in_one_arm_makes_a_yielded_tile_anew_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "o_ptr": "*fp32", "B": "constexpr", "TRIPS": "constexpr"},
    constexprs={"B": B, "TRIPS": TRIPS},
    args=[Arg("x", IN, "float32", (G * B,)), Arg("y", IN, "float32", (G * B,)),
          Arg("o", OUT, "float32", (G * B,))],
    grid=(G,), reference=reference, make_inputs=make_inputs,
    expect_ir={"passes/2-target-independent/07-bufferize.mlir": {"memref.alloc()": 3}},
)
