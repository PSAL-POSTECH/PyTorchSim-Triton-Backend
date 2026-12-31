"""Two columns in every 32 of y, 96 rows of 256 in the scratchpad (Arg.memory), stored 32 rows at a time: the lane they
start at is known only at run time. Breaks if a lane, or a row, beside them loses what y held there."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

R, C, N, BR, BC = 96, 256, 2, 32, 32


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_two_columns_from_any_lane(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr,
                                                           N: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
        c = tl.arange(0, N)[None, :]
        for r0 in range(0, R, BR):
            r = r0 + tl.arange(0, BR)[:, None]
            for c0 in range(0, C, BC):
                at = r * C + c0 + c
                tl.store(y_ptr + at, tl.load(x_ptr + at) * 2)

    return tile_scratchpad_argument_two_columns_from_any_lane


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, C, generator=g), "y": torch.randn(R, C, generator=g)}


def reference(inputs):
    import torch
    stored = torch.arange(C) % BC < N
    return {"y": torch.where(stored, inputs["x"].reshape(R, C) * 2, inputs["y"].reshape(R, C))}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_two_columns_from_any_lane", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "N": "constexpr",
               "BR": "constexpr", "BC": "constexpr"},
    constexprs={"R": R, "C": C, "N": N, "BR": BR, "BC": BC},
    args=[Arg("x", IN, "float32", (R, C)), Arg("y", INOUT, "float32", (R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
