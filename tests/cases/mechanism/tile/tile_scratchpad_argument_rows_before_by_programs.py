"""Each of x's rows plus the row before it, none before the first, eight rows a program; x and y in the scratchpad
(Arg.memory). Breaks if the first program's tile, which starts a row before x, is read from an address worked out as if
no start could be negative."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, B = 32, 256, 8


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_before_by_programs(x_ptr, y_ptr, C: tl.constexpr, B: tl.constexpr):
        r, c = (tl.program_id(0) * B + tl.arange(0, B))[:, None], tl.arange(0, C)[None, :]
        before = tl.load(x_ptr + (r - 1) * C + c, mask=r - 1 >= 0, other=0.0)
        tl.store(y_ptr + r * C + c, tl.load(x_ptr + r * C + c) + before)

    return tile_scratchpad_argument_rows_before_by_programs


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    import torch
    x = inputs["x"].reshape(R, C)
    return {"y": x + torch.nn.functional.pad(x[:-1], (0, 0, 1, 0))}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_before_by_programs", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "C": "constexpr", "B": "constexpr"},
    constexprs={"C": C, "B": B},
    args=[Arg("x", IN, "float32", (R, C), SCRATCHPAD), Arg("y", OUT, "float32", (R, C), SCRATCHPAD)],
    grid=(R // B,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 0}},
)
