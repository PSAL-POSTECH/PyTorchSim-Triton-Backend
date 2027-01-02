"""The sums of 48 elements of x from each of 256 rows' first on, 40 columns over the lanes in the scratchpad in another
order than memory's (Arg.sizes), read 16 at a time. The last 8 lie in the next row, which is not beside the row in the
slot: a tile that starts in the first row was taken to stay there, and read the pad. It is refused."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec
from pytorchsim_triton_compiler.contract.stop import Reason, Stop

Z, Y, C, BZ, BC = 32, 16, 40, 16, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_parts_past_the_end_of_a_row(x_ptr, y_ptr, Z: tl.constexpr, Y: tl.constexpr,
                                                             C: tl.constexpr, BZ: tl.constexpr, BC: tl.constexpr):
        for z0 in range(0, Z // 2, BZ):
            z = z0 + tl.arange(0, BZ)[:, None, None]
            y = tl.arange(0, Y)[None, :, None]
            total = tl.full([BZ, Y, BC], 0, tl.float32)
            for c0 in range(0, 48, BC):
                c = c0 + tl.arange(0, BC)[None, None, :]
                total += tl.load(x_ptr + (c + C * y + C * Y * z)) * (c + 1)
            tl.store(y_ptr + (y + Y * z), tl.sum(total, 2)[:, :, None])

    return tile_scratchpad_argument_parts_past_the_end_of_a_row


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-8, 8, (Z * Y * C,), generator=g).float()}


def reference(inputs):
    import torch
    at = torch.arange(Z // 2 * Y)[:, None] * C + torch.arange(48)
    return {"y": (inputs["x"][at] * torch.arange(1, 49)).sum(1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_parts_past_the_end_of_a_row", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "Z": "constexpr", "Y": "constexpr", "C": "constexpr",
               "BZ": "constexpr", "BC": "constexpr"},
    constexprs={"Z": Z, "Y": Y, "C": C, "BZ": BZ, "BC": BC},
    args=[Arg("x", IN, "float32", (Z * Y * C,), SCRATCHPAD, sizes=(Y, Z, C), strides=(C, C * Y, 1), assigned=True),
          Arg("y", OUT, "float32", (Z // 2 * Y,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect="refuse", expect_stop=Stop("target-independent", Reason.SCRATCHPAD_ARGUMENT),
    expect_why="the tile's elements are at no one step of the slot's",
)
