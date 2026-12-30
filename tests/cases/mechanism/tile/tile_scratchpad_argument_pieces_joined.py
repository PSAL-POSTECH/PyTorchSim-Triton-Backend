"""x, 16 columns, and z, 24, both in the scratchpad (Arg.memory), joined along their last dimension: z's load starts 16
columns before the tensor and is masked there, and the rows lie over the lanes of the tile. Breaks if a masked load is
placed by where its tile starts, not by the first element that moves."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, X, Z = 256, 16, 24


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_pieces_joined(
            x_ptr, z_ptr, y_ptr, R: tl.constexpr, X: tl.constexpr, Z: tl.constexpr, B: tl.constexpr):
        r, c = tl.arange(0, R)[:, None], tl.arange(0, B)[None, :]
        x = tl.load(x_ptr + r * X + c, mask=c < X, other=0.0)
        z = tl.load(z_ptr + r * Z + c - X, mask=(c >= X) & (c < X + Z), other=0.0)
        tl.store(y_ptr + r * B + c, tl.where(c < X, x, z))

    return tile_scratchpad_argument_pieces_joined


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((R, X), generator=g), "z": torch.randn((R, Z), generator=g)}


def reference(inputs):
    import torch
    return {"y": torch.cat([inputs["x"], inputs["z"], torch.zeros(R, 64 - X - Z)], 1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_pieces_joined", kernel=kernel,
    signature={"x_ptr": "*fp32", "z_ptr": "*fp32", "y_ptr": "*fp32",
               "R": "constexpr", "X": "constexpr", "Z": "constexpr", "B": "constexpr"},
    constexprs={"R": R, "X": X, "Z": Z, "B": 64},
    args=[Arg("x", IN, "float32", (R, X), SCRATCHPAD), Arg("z", IN, "float32", (R, Z), SCRATCHPAD),
          Arg("y", OUT, "float32", (R, 64))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
