"""Each trip adds a carried tile up and then loads the next one: the sum is taken before the load writes over what
it reads. Breaks it: the load in the carried tile, and a sum copied into its own tile only at the end of the trip."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

B, TRIPS = 64, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_carried_tile_read_then_loaded_anew_kernel(x_ptr, y_ptr, o_ptr,
                                                       B: tl.constexpr, TRIPS: tl.constexpr):
        r = tl.arange(0, B)
        s = tl.zeros((B,), dtype=tl.float32)
        d = tl.load(x_ptr + r)
        for i in range(TRIPS):
            s = d + s
            d = tl.load(y_ptr + i * B + r)
        tl.store(o_ptr + r, s)

    return loop_carried_tile_read_then_loaded_anew_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(8 * B, generator=g), "y": torch.randn(8 * B, generator=g)}


def reference(inputs):
    import torch
    x, y = inputs["x"].reshape(-1, B), inputs["y"].reshape(-1, B)
    s, d = torch.zeros(B), x[0]
    for i in range(TRIPS):
        s, d = d + s, y[i]
    return {"o": s}


SPEC = KernelSpec(
    name="loop_carried_tile_read_then_loaded_anew_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "o_ptr": "*fp32", "B": "constexpr", "TRIPS": "constexpr"},
    constexprs={"B": B, "TRIPS": TRIPS},
    args=[Arg("x", IN, "float32", (8 * B,)), Arg("y", IN, "float32", (8 * B,)),
          Arg("o", OUT, "float32", (B,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    expect_ir={"passes/2-target-independent/07-bufferize.mlir": {"memref.alloc()": 2}},
)
