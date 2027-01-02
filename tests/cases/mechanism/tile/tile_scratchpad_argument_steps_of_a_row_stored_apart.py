"""Rows w[Z, Y, X] written over rows 61 and 62 of the matrices x[Z, Y, N, X] in the scratchpad, 4 of Z a step: a lane holds the
step's rows of both slots apart. Breaks if the move takes the source's rows of a lane for one run."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

Z, Y, N, X, BZ = 32, 16, 64, 64, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_steps_of_a_row_stored_apart(w_ptr, x_ptr, Z: tl.constexpr, Y: tl.constexpr,
                                                             N: tl.constexpr, X: tl.constexpr, BZ: tl.constexpr):
        for z0 in range(0, Z, BZ):
            z = z0 + tl.arange(0, BZ)[:, None, None]
            y = tl.arange(0, Y)[None, :, None]
            x = tl.arange(0, X)[None, None, :]
            w = tl.load(w_ptr + (x + X * y + Y * X * z))
            tl.store(x_ptr + (61 * X + x + N * X * y + Y * N * X * z), w)
            tl.store(x_ptr + (62 * X + x + N * X * y + Y * N * X * z), w)

    return tile_scratchpad_argument_steps_of_a_row_stored_apart


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"w": torch.randn(Z * Y * X, generator=g), "x": torch.randn(Z * Y * N * X, generator=g)}


def reference(inputs):
    x = inputs["x"].clone().reshape(Z, Y, N, X)
    x[:, :, 61:63] = inputs["w"].reshape(Z, Y, 1, X)
    return {"x": x.reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_steps_of_a_row_stored_apart", kernel=kernel,
    signature={"w_ptr": "*fp32", "x_ptr": "*fp32", "Z": "constexpr", "Y": "constexpr", "N": "constexpr",
               "X": "constexpr", "BZ": "constexpr"},
    constexprs={"Z": Z, "Y": Y, "N": N, "X": X, "BZ": BZ},
    args=[Arg("w", IN, "float32", (Z * Y * X,), SCRATCHPAD, sizes=(Y, Z, X), strides=(X, Y * X, 1), assigned=True),
          Arg("x", INOUT, "float32", (Z * Y * N * X,), SCRATCHPAD, sizes=(Y, Z, N, X),
              strides=(N * X, Y * N * X, X, 1), assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
