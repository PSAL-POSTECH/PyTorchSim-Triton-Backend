"""x, y and z, 1024 rows of 16, 24 and 24 in the scratchpad (Arg.memory), read side by side into rows of 64 as a
concatenation reads its parts, y and z from before their first element on. Breaks if the slots put the short rows over
the lanes, or if a part that starts before its tensor is refused or takes a row of its neighbour."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, X, Y, Z = 1024, 16, 24, 24


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_joined_by_rows(x_ptr, y_ptr, z_ptr, o_ptr, N: tl.constexpr, X: tl.constexpr,
                                                Y: tl.constexpr, Z: tl.constexpr):
        row, c = tl.arange(0, N)[:, None], tl.arange(0, X + Y + Z)[None, :]
        x = tl.load(x_ptr + row * X + c, mask=c < X, other=0.0)
        y = tl.load(y_ptr + row * Y + c - X, mask=(c >= X) & (c < X + Y), other=0.0)
        z = tl.load(z_ptr + row * Z + c - (X + Y), mask=c >= X + Y, other=0.0)
        tl.store(o_ptr + row * (X + Y + Z) + c, tl.where(c < X, x, tl.where(c < X + Y, y, z)))

    return tile_scratchpad_argument_joined_by_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(N, n, generator=g).to(torch.bfloat16) for k, n in (("x", X), ("y", Y), ("z", Z))}


def reference(inputs):
    import torch
    return {"o": torch.cat([inputs[k].view(N, -1) for k in "xyz"], 1).reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_joined_by_rows", kernel=kernel,
    signature={**dict.fromkeys(("x_ptr", "y_ptr", "z_ptr", "o_ptr"), "*bf16"),
               **dict.fromkeys(("N", "X", "Y", "Z"), "constexpr")},
    constexprs={"N": N, "X": X, "Y": Y, "Z": Z},
    args=[Arg("x", IN, "bfloat16", (N, X), SCRATCHPAD), Arg("y", IN, "bfloat16", (N, Y), SCRATCHPAD),
          Arg("z", IN, "bfloat16", (N, Z), SCRATCHPAD), Arg("o", OUT, "bfloat16", (N, X + Y + Z))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
