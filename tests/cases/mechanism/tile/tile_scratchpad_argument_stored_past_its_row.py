"""y, one row of 256 in the scratchpad (Arg.memory), stored by a tile of 8 rows masked to the rows there are, as a block
longer than an axis of one stores. Breaks if the tile's rows, which step no element of the slot, make a view of stride 0
or if another row than the first is stored."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N = 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_stored_past_its_row(x_ptr, y_ptr, N: tl.constexpr):
        rows, at = tl.program_id(0) * 8 + tl.arange(0, 8)[:, None], tl.arange(0, N)[None, :]
        x = tl.load(x_ptr + rows * N + at)
        tl.store(y_ptr + at + rows * 0, x * 2.0, mask=rows < 1)

    return tile_scratchpad_argument_stored_past_its_row


def make_inputs(torch, seed=0):
    return {"x": torch.randn(8 * N, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"][:N] * 2.0}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_stored_past_its_row", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr"}, constexprs={"N": N},
    args=[Arg("x", IN, "float32", (8 * N,)), Arg("y", OUT, "float32", (1, N), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 1}},
)
