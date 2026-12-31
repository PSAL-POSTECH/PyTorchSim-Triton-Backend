"""The maximum of three of x's 48 rows at every second row, in a block of 32 of which 24 are stored, rows before the
first and past the last left out; x and y in the scratchpad (Arg.memory). Breaks if a read that starts at the tile's
second row ends past the tile: the window's first read ends where 2 * r - 1 reaches 48, at row 25 of the block, and the
tile is cut to 24."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, B = 48, 256, 32


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_window_of_three(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
        c, r = tl.arange(0, C)[:, None], tl.program_id(0) * B + tl.arange(0, B)[None, :]
        most = tl.full((C, B), float("-inf"), tl.float32)
        for d in tl.static_range(3):
            row = r * 2 + d - 1
            most = tl.maximum(most, tl.load(x_ptr + row * C + c, mask=(row >= 0) & (row < R), other=float("-inf")))
        tl.store(y_ptr + r * C + c, most, mask=r < R // 2)

    return tile_scratchpad_argument_window_of_three


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    import torch
    x = torch.nn.functional.pad(inputs["x"].reshape(R, C), (0, 0, 1, 1), value=float("-inf"))
    return {"y": x.unfold(0, 3, 2).amax(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_window_of_three", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "B": "constexpr"},
    constexprs={"R": R, "C": C, "B": B},
    args=[Arg("x", IN, "float32", (R, C), SCRATCHPAD), Arg("y", OUT, "float32", (R // 2, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 0}},
)
