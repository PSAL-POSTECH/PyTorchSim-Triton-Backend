"""A `while` whose condition reads a carried tile that its body only makes anew: the condition hands on fewer tiles
than it takes. Breaks it: a carried tile the condition does not hand on, which has no buffer of its own."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

B, TRIPS = 64, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_while_condition_reads_a_carried_tile_kernel(x_ptr, y_ptr, o_ptr, trips, B: tl.constexpr):
        r = tl.arange(0, B)
        left = tl.zeros((B,), dtype=tl.float32) + trips
        s = tl.zeros((B,), dtype=tl.float32)
        i = 0
        while tl.max(left, axis=0) > 0.0:
            s = s * 0.5 + tl.load(x_ptr + i * B + r)
            i += 1
            left = tl.load(y_ptr + r) * 0.0 + (trips - i)
        tl.store(o_ptr + r, s)

    return loop_while_condition_reads_a_carried_tile_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(8 * B, generator=g), "y": torch.randn(8 * B, generator=g)}


def reference(inputs):
    import torch
    x, y = inputs["x"].reshape(-1, B), inputs["y"].reshape(-1, B)
    s = torch.zeros(B)
    for i in range(TRIPS):
        s = s * 0.5 + x[i]
    return {"o": s}


SPEC = KernelSpec(
    name="loop_while_condition_reads_a_carried_tile_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "o_ptr": "*fp32", "trips": "i32", "B": "constexpr"},
    constexprs={"B": B},
    args=[Arg("x", IN, "float32", (8 * B,)), Arg("y", IN, "float32", (8 * B,)),
          Arg("o", OUT, "float32", (B,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    expect_ir={"passes/2-target-independent/07-bufferize.mlir": {"memref.alloc()": 4}},
    extra={"scalar_args": [("trips", "int32_t")], "scalar_values": {"trips": TRIPS}},
)
