"""The second of x's two rows of 256, in the scratchpad (Arg.memory), read 128 columns from column 64: each half is
carried across the lanes from that row of its lane round. Breaks if a tile off lane 0 is only taken from a tensor of
one row, or its start, a constant, is asked for a divisor."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N = 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_off_lane_0_of_a_row(x_ptr, y_ptr, N: tl.constexpr):
        at = tl.arange(0, N)
        tl.store(y_ptr + at, tl.load(x_ptr + 2 * N + 64 + at) * 2.0)

    return tile_scratchpad_argument_off_lane_0_of_a_row


def make_inputs(torch, seed=0):
    return {"x": torch.randn(2, 2 * N, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"][1, 64:64 + N] * 2.0}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_off_lane_0_of_a_row", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr"}, constexprs={"N": N},
    args=[Arg("x", IN, "float32", (2, 2 * N), SCRATCHPAD), Arg("y", OUT, "float32", (N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 1, "pytorchsim.convert_layout": 2}},
)
