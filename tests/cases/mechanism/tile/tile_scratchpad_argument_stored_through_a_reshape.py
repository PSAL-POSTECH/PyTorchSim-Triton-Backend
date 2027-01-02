"""Twice x and its square, x read as G groups of R rows and y stored as the G * R rows they are, both in the scratchpad
(Arg.memory). Breaks if what makes the tile writes a buffer of its own, which a copy then takes to y."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

G, R, C = 4, 16, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_stored_through_a_reshape(x_ptr, y_ptr, G: tl.constexpr, R: tl.constexpr,
                                                          C: tl.constexpr):
        g, r, c, rows = tl.arange(0, G), tl.arange(0, R), tl.arange(0, C), tl.arange(0, G * R)
        x = tl.load(x_ptr + (g[:, None, None] * R + r[None, :, None]) * C + c[None, None, :])
        tl.store(y_ptr + rows[:, None] * C + c[None, :], (x * x + x + x).reshape(G * R, C))

    return tile_scratchpad_argument_stored_through_a_reshape


def make_inputs(torch, seed=0):
    return {"x": torch.randn(G * R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    x = inputs["x"].reshape(G * R, C)
    return {"y": x * x + x + x}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_stored_through_a_reshape", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "G": "constexpr", "R": "constexpr", "C": "constexpr"},
    constexprs={"G": G, "R": R, "C": C},
    args=[Arg("x", IN, "float32", (G * R, C), SCRATCHPAD), Arg("y", OUT, "float32", (G * R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-6, atol=1e-6,
    expect_ir={"2-target-independent.mlir": {"memref.alloc": 0}},
)
