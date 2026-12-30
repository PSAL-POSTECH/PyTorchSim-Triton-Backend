"""x and y, 32 rows of 256 in the scratchpad (Arg.memory), read and written 64 columns a program: a program's tile starts
in lane 0 or 64, which is known only at run time. Breaks if the lanes a tile is shifted by are fixed when the kernel is
compiled, or if a program's store reaches the lanes that hold the other half of its round."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, W, C = 32, 256, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_by_halves(x_ptr, y_ptr, R: tl.constexpr, W: tl.constexpr, C: tl.constexpr):
        at = tl.arange(0, R)[:, None] * W + tl.program_id(0) * C + tl.arange(0, C)[None, :]
        tl.store(y_ptr + at, tl.load(x_ptr + at) * 2.0)

    return tile_scratchpad_argument_by_halves


def make_inputs(torch, seed=0):
    return {"x": torch.randn((R, W), generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"] * 2.0}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_by_halves", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "W": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "W": W, "C": C},
    args=[Arg("x", IN, "float32", (R, W), SCRATCHPAD), Arg("y", OUT, "float32", (R, W), SCRATCHPAD)],
    grid=(W // C,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
