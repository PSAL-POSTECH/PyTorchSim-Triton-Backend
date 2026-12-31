"""Columns 0 to 64 of a, whose rows are 64 long, joined in one tile of 256 to columns 64 to 256 of each head of x, both in
the scratchpad: the second fills a part of the tile from the lane it is in. Breaks if a part off lane 0 must cross the
lanes, or if its copy writes the lanes before it."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

S, H, C, D = 128, 2, 256, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_joined_in_its_lanes(
            a_ptr, x_ptr, y_ptr, S: tl.constexpr, H: tl.constexpr, C: tl.constexpr, D: tl.constexpr):
        head = tl.arange(0, H)[:, None, None]
        row = tl.arange(0, S)[None, :, None]
        column = tl.arange(0, C)[None, None, :]
        a = tl.load(a_ptr + row * D + head * S * D + column, mask=column < D, other=0.0)
        x = tl.load(x_ptr + head * C + D + row * H * C + (-D + column), mask=column >= D, other=0.0)
        tl.store(y_ptr + head * S * C + row * C + column, tl.where(column < D, a, x))

    return tile_scratchpad_argument_joined_in_its_lanes


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(H * S, D, generator=g), "x": torch.randn(S, H * C, generator=g)}


def reference(inputs):
    import torch
    x = inputs["x"].reshape(S, H, C).transpose(0, 1)
    return {"y": torch.cat([inputs["a"].reshape(H, S, D), x[..., D:]], -1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_joined_in_its_lanes", kernel=kernel,
    signature={"a_ptr": "*fp32", "x_ptr": "*fp32", "y_ptr": "*fp32", **{k: "constexpr" for k in ("S", "H", "C", "D")}},
    constexprs={"S": S, "H": H, "C": C, "D": D},
    args=[Arg("a", IN, "float32", (H * S, D), SCRATCHPAD), Arg("x", IN, "float32", (S, H * C), SCRATCHPAD),
          Arg("y", OUT, "float32", (H, S, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=0, atol=0,
)
