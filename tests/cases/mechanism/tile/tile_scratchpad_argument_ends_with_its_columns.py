"""x, 256 rows of 200 columns, doubled into a tensor in the scratchpad (Arg.memory) by two programs of 128 rows, each a
tile of 256 columns masked to the 200 there are: the lanes past them are the slot's padding in every program, so the
doubled tile is written there itself. Breaks if a select against what the slot holds, or a buffer for the tile, is left."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, B, P = 256, 200, 128, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_ends_with_its_columns(x_ptr, y_ptr, C: tl.constexpr, B: tl.constexpr, P: tl.constexpr):
        r = tl.program_id(0) * B + tl.arange(0, B)[:, None]
        c = tl.program_id(1) * P + tl.arange(0, P)[None, :]
        x = tl.load(x_ptr + r * C + c, mask=c < C, other=0.0)
        tl.store(y_ptr + r * C + c, x * 2.0, mask=c < C)

    return tile_scratchpad_argument_ends_with_its_columns


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"] * 2.0}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_ends_with_its_columns", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "C": "constexpr", "B": "constexpr", "P": "constexpr"},
    constexprs={"C": C, "B": B, "P": P},
    args=[Arg("x", IN, "float32", (R, C)), Arg("y", OUT, "float32", (R, C), SCRATCHPAD)],
    grid=(R // B, 1), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"arith.select": 0, "memref.alloc(": 1}},
)
