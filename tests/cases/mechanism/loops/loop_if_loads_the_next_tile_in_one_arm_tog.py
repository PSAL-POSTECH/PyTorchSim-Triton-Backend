"""Each trip but the last loads the tile of the next: the arm that loads and the one that hands the old tile on leave it
in one buffer, the one the loop carries. Breaks it: a buffer that differs by the arm, which the TOG cannot name."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

B, TRIPS = 128, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_if_loads_the_next_tile_in_one_arm_tog(x_ptr, o_ptr, B: tl.constexpr, TRIPS: tl.constexpr):
        r = tl.arange(0, B)
        s = tl.zeros((B,), dtype=tl.float32)
        a = tl.load(x_ptr + r)
        for i in range(TRIPS):
            s = s * 0.5 + a
            if i < TRIPS - 1:
                a = tl.load(x_ptr + (i + 1) * B + r)
        tl.store(o_ptr + r, s)

    return loop_if_loads_the_next_tile_in_one_arm_tog


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(TRIPS * B, generator=g)}


def reference(inputs):
    import torch
    s = torch.zeros(B)
    for a in inputs["x"].reshape(TRIPS, B):
        s = s * 0.5 + a
    return {"o": s}


SPEC = KernelSpec(
    name="loop_if_loads_the_next_tile_in_one_arm_tog", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "B": "constexpr", "TRIPS": "constexpr"},
    constexprs={"B": B, "TRIPS": TRIPS},
    args=[Arg("x", IN, "float32", (TRIPS * B,)), Arg("o", OUT, "float32", (B,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-6, atol=1e-6,
    expect_ir={"passes/2-target-independent/07-bufferize.mlir": {"memref.alloc()": 2}},
)
