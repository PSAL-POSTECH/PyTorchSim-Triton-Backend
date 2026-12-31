"""x, 1024 x 32 in the scratchpad (Arg.memory) with the 1024 over the lanes, scaled 512 of them by 16 of the 32 a tile.
Breaks if a tile that starts at a later one of the 32 is taken for one that starts off lane 0."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, T, B = 1024, 32, 512, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_read_in_parts(
            x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, T: tl.constexpr, B: tl.constexpr):
        for r0 in range(0, R, T):
            r = r0 + tl.arange(0, T)[:, None]
            for c0 in range(0, C, B):
                c = c0 + tl.arange(0, B)[None, :]
                tl.store(y_ptr + r * C + c, tl.load(x_ptr + r * C + c) * 2.0)

    return tile_scratchpad_argument_rows_read_in_parts


def make_inputs(torch, seed=0):
    return {"x": torch.randn((R, C), generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"] * 2.0}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_read_in_parts", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "T": "constexpr",
               "B": "constexpr"},
    constexprs={"R": R, "C": C, "T": T, "B": B},
    args=[Arg("x", IN, "float32", (R, C), SCRATCHPAD), Arg("y", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
