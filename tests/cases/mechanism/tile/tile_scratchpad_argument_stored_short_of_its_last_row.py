"""An output in the scratchpad whose storage ends 128 elements before its last row of 192 does, where the next tensor begins.
Breaks if the slot is copied out past the storage's end, over the tensor behind it."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, N, B = 21, 192, 4096, 32


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_stored_short_of_its_last_row(x_ptr, o_ptr, z_ptr, R: tl.constexpr, C: tl.constexpr,
                                                              B: tl.constexpr):
        i, j = tl.arange(0, B)[:, None], tl.arange(0, 256)[None, :]
        mask = (i < R) & (j < C)
        x = tl.load(x_ptr + i * C + j, mask=mask, other=0.0)
        tl.store(o_ptr + i * C + j, x + 1, mask=mask)
        tl.store(z_ptr + i * C + j, x + 2, mask=mask)

    return tile_scratchpad_argument_stored_short_of_its_last_row


def make_inputs(torch, seed=0):
    return {"x": torch.randn((R, C), generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    import torch
    o = torch.zeros(N)
    o[:R * C] = (inputs["x"] + 1).reshape(-1)
    return {"o": o, "z": inputs["x"] + 2}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_stored_short_of_its_last_row", kernel=kernel,
    signature={**dict.fromkeys(("x_ptr", "o_ptr", "z_ptr"), "*fp32"), **dict.fromkeys(("R", "C", "B"), "constexpr")},
    constexprs={"R": R, "C": C, "B": B},
    args=[Arg("x", IN, "float32", (R, C)), Arg("o", OUT, "float32", (N,), SCRATCHPAD, sizes=(R + 1, C), assigned=True),
          Arg("z", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
