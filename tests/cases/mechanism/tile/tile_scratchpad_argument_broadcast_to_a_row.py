"""x, 28 rows of 1024, and m, one value a row, both in the scratchpad (Arg.memory): x has its columns over the lanes, m
its rows. m is converted to every lane before it is broadcast. Breaks if x, 1024 times as large, is turned to the lanes
of m and back."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 28, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_broadcast_to_a_row(x_ptr, m_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr,
                                                    B: tl.constexpr):
        r, c = tl.arange(0, B)[:, None], tl.arange(0, C)[None, :]
        x = tl.load(x_ptr + r * C + c, mask=r < R)
        tl.store(y_ptr + r * C + c, x - tl.load(m_ptr + r, mask=r < R), mask=r < R)

    return tile_scratchpad_argument_broadcast_to_a_row


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, C, generator=g), "m": torch.randn(R, generator=g)}


def reference(inputs):
    return {"y": inputs["x"].reshape(R, C) - inputs["m"].reshape(R, 1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_broadcast_to_a_row", kernel=kernel,
    signature={"x_ptr": "*fp32", "m_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr",
               "B": "constexpr"},
    constexprs={"R": R, "C": C, "B": 32},
    args=[Arg("x", IN, "float32", (R, C), SCRATCHPAD), Arg("m", IN, "float32", (R,), SCRATCHPAD),
          Arg("y", OUT, "float32", (R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 0, "pytorchsim.convert_layout": 1}},
)
