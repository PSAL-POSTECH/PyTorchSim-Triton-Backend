"""A row of 256 joined from 64 of x and 192 of y, two scratchpad tensors (Arg.sizes), as a rotary embedding joins what
it turns to what it passes on: y's tile starts 64 before the tensor, whose rows are no multiple of the lanes. Breaks if
a tile that starts before its tensor is taken for one that starts in lane 0."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, X, Y = 128, 64, 192


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_concatenated_past_a_row_of_lanes(x_ptr, y_ptr, z_ptr, R: tl.constexpr,
                                                                  X: tl.constexpr, Y: tl.constexpr):
        r, c = tl.arange(0, R)[:, None], tl.arange(0, X + Y)[None, :]
        x = tl.load(x_ptr + r * X + c, mask=c < X, other=0.0)
        y = tl.load(y_ptr + r * Y + c - X, mask=c >= X, other=0.0)
        tl.store(z_ptr + r * (X + Y) + c, tl.where(c < X, x, y))

    return tile_scratchpad_argument_concatenated_past_a_row_of_lanes


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(R * n, generator=g).to(torch.bfloat16) for k, n in (("x", X), ("y", Y))}


def reference(inputs):
    import torch
    return {"z": torch.cat([inputs["x"].reshape(R, X), inputs["y"].reshape(R, Y)], 1).reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_concatenated_past_a_row_of_lanes", kernel=kernel,
    signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "z_ptr": "*bf16", "R": "constexpr", "X": "constexpr",
               "Y": "constexpr"},
    constexprs={"R": R, "X": X, "Y": Y},
    args=[Arg("x", IN, "bfloat16", (R * X,), SCRATCHPAD, sizes=(R, X), strides=(X, 1)),
          Arg("y", IN, "bfloat16", (R * Y,), SCRATCHPAD, sizes=(R, Y), strides=(Y, 1)),
          Arg("z", OUT, "bfloat16", (R * (X + Y),), SCRATCHPAD, sizes=(R, X + Y), strides=(X + Y, 1))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
