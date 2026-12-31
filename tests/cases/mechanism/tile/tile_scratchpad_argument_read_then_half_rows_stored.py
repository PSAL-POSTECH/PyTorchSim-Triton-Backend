"""x, 28 rows of 128 in the scratchpad (Arg.memory), read, the second half of each row then overwritten by a tile in
the lanes of the first, and x as it was read written to y. Breaks if the read is a view of x's slot: y then holds what
was stored."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 28, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_read_then_half_rows_stored(x_ptr, z_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr,
                                                            B: tl.constexpr):
        r, c = tl.arange(0, B)[:, None], tl.arange(0, C)[None, :]
        at = r * C + c
        old = tl.load(x_ptr + at, mask=r < R, other=0.0)
        new = tl.load(z_ptr + at, mask=r < R, other=0.0)
        tl.store(x_ptr + at + C // 2, new, mask=(r < R) & (c < C // 2))
        tl.store(y_ptr + at, old + new, mask=r < R)

    return tile_scratchpad_argument_read_then_half_rows_stored


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, C, generator=g), "z": torch.randn(R, C, generator=g)}


def reference(inputs):
    x = inputs["x"].clone()
    x[:, C // 2:] = inputs["z"][:, :C // 2]
    return {"x": x, "y": inputs["x"] + inputs["z"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_read_then_half_rows_stored", kernel=kernel,
    signature={"x_ptr": "*fp32", "z_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr",
               "B": "constexpr"},
    constexprs={"R": R, "C": C, "B": 32},
    args=[Arg("x", INOUT, "float32", (R, C), SCRATCHPAD), Arg("z", IN, "float32", (R, C), SCRATCHPAD),
          Arg("y", OUT, "float32", (R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
