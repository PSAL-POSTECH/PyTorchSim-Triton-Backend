"""The sums of 512 rows of x, 47 columns over the lanes in the scratchpad in another order than memory's (Arg.sizes),
read 16 columns and 256 rows at a time. Breaks if a tile's first element is not told apart into row and column."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

Z, Y, C, BZ, BC = 32, 16, 47, 16, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_parts_of_a_row_stored_apart(x_ptr, y_ptr, Z: tl.constexpr, Y: tl.constexpr,
                                                             C: tl.constexpr, BZ: tl.constexpr, BC: tl.constexpr):
        for z0 in range(0, Z, BZ):
            z = z0 + tl.arange(0, BZ)[:, None, None]
            y = tl.arange(0, Y)[None, :, None]
            total = tl.full([BZ, Y, BC], 0, tl.float32)
            for c0 in range(0, C, BC):
                c = c0 + tl.arange(0, BC)[None, None, :]
                total += tl.load(x_ptr + (c + C * y + C * Y * z), mask=c < C, other=0.0) * (c + 1)
            tl.store(y_ptr + (y + Y * z), tl.sum(total, 2)[:, :, None])

    return tile_scratchpad_argument_parts_of_a_row_stored_apart


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-8, 8, (Z * Y * C,), generator=g).float()}


def reference(inputs):
    import torch
    return {"y": (inputs["x"].reshape(Z, Y, C) * torch.arange(1, C + 1)).sum(2).flatten()}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_parts_of_a_row_stored_apart", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "Z": "constexpr", "Y": "constexpr", "C": "constexpr",
               "BZ": "constexpr", "BC": "constexpr"},
    constexprs={"Z": Z, "Y": Y, "C": C, "BZ": BZ, "BC": BC},
    args=[Arg("x", IN, "float32", (Z * Y * C,), SCRATCHPAD, sizes=(Y, Z, C), strides=(C, C * Y, 1), assigned=True),
          Arg("y", OUT, "float32", (Z * Y,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
