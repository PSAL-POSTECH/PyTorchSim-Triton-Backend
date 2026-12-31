"""x and y, 4 heads of 1024 rows of 64 in the scratchpad (Arg.memory), joined into rows of 128 by a loop over the
rows: y is read from 64 elements before the trip's first. Breaks if a tile is skipped to its tensor only when its first
element is a constant: the trip's then may lie in any lane, and is refused."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, N, C, STEP = 4, 1024, 64, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_joined_in_a_loop(x_ptr, y_ptr, o_ptr, H: tl.constexpr, N: tl.constexpr,
                                                  C: tl.constexpr, STEP: tl.constexpr):
        h, c = tl.arange(0, H)[:, None, None], tl.arange(0, 2 * C)[None, None, :]
        for start in range(0, N, STEP):
            row = start + tl.arange(0, STEP)[None, :, None]
            at = h * (N * C) + row * C + c
            x = tl.load(x_ptr + at, mask=c < C, other=0.0)
            y = tl.load(y_ptr + at - C, mask=c >= C, other=0.0)
            tl.store(o_ptr + h * (2 * N * C) + row * (2 * C) + c, tl.where(c < C, x, y))

    return tile_scratchpad_argument_joined_in_a_loop


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(H * N * C, generator=g).to(torch.bfloat16) for k in "xy"}


def reference(inputs):
    import torch
    return {"o": torch.cat([inputs[k].view(H, N, C) for k in "xy"], 2).reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_joined_in_a_loop", kernel=kernel,
    signature={**dict.fromkeys(("x_ptr", "y_ptr", "o_ptr"), "*bf16"),
               **dict.fromkeys(("H", "N", "C", "STEP"), "constexpr")},
    constexprs={"H": H, "N": N, "C": C, "STEP": STEP},
    args=[Arg("x", IN, "bfloat16", (H, N, C), SCRATCHPAD), Arg("y", IN, "bfloat16", (H, N, C), SCRATCHPAD),
          Arg("o", OUT, "bfloat16", (H, N, 2 * C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
