"""x, Z rows of 16 groups of 3 * 256, whose last 256 of a group are two heads of 128: a tile of 32 heads is read at
`y // 2 * 768 + (c + y * 128) % 256 + 512`, scaled by m, one value a row and head, and stored to a slot whose lanes take
c. Breaks if the remainder, whose c never reaches 128, is a wrap of the sum: the load is then one address an element."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

Z, Y, C = 256, 32, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_remainder_of_a_sum_splits_an_axis(x_ptr, m_ptr, y_ptr, Z: tl.constexpr, Y: tl.constexpr, C: tl.constexpr,
                                               B: tl.constexpr):
        y, c = tl.arange(0, Y)[None, :, None], tl.arange(0, C)[None, None, :]
        for z0 in range(0, Z, B):
            z = z0 + tl.arange(0, B)[:, None, None]
            x = tl.load(x_ptr + z * (Y // 2 * 6 * C) + y // 2 * (6 * C) + 4 * C + (c + y * C) % (2 * C))
            tl.store(y_ptr + z * (Y * C) + y * C + c, x * tl.load(m_ptr + z * Y + y))

    return tile_remainder_of_a_sum_splits_an_axis


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(Z, Y // 2, 6 * C, generator=g), "m": torch.randn(Z, Y, generator=g)}


def reference(inputs):
    x = inputs["x"].reshape(Z, Y // 2, 6 * C)[:, :, 4 * C:].reshape(Z, Y, C)
    return {"y": x * inputs["m"].reshape(Z, Y, 1)}


SPEC = KernelSpec(
    name="tile_remainder_of_a_sum_splits_an_axis", kernel=kernel,
    signature={"x_ptr": "*fp32", "m_ptr": "*fp32", "y_ptr": "*fp32", "Z": "constexpr", "Y": "constexpr",
               "C": "constexpr", "B": "constexpr"},
    constexprs={"Z": Z, "Y": Y, "C": C, "B": 128},
    args=[Arg("x", IN, "float32", (Z, Y // 2, 6 * C)), Arg("m", IN, "float32", (Z, Y), SCRATCHPAD),
          Arg("y", OUT, "float32", (Z, Y, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"togsim.runtime_attribute.index": 0, "pytorchsim.transfer": 1}},
)
