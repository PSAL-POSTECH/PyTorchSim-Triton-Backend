"""x, 32 rows of 256, doubled into a tensor in the scratchpad (Arg.memory) 16 columns at a time: the lane a tile starts
at, a multiple of 16, is known only at run time. Breaks if the tile is stored from lane 0, or if the lanes of the
round it does not take lose what the tiles before it left there."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, B = 32, 256, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_stored_from_any_lane(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr,
                                                      B: tl.constexpr):
        r, c = tl.arange(0, R)[:, None], tl.arange(0, B)[None, :]
        for c0 in range(0, C, B):
            at = r * C + c0 + c
            tl.store(y_ptr + at, tl.load(x_ptr + at) * 2)

    return tile_scratchpad_argument_stored_from_any_lane


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"].reshape(R, C) * 2}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_stored_from_any_lane", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "B": "constexpr"},
    constexprs={"R": R, "C": C, "B": B},
    args=[Arg("x", IN, "float32", (R, C)), Arg("y", OUT, "float32", (R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
