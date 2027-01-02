"""x, y and z, rows of 2048, 2048 and 4096 in the scratchpad (Arg.memory), joined into rows of 8192 whose columns lie
over the lanes, stored with the rows innermost: every part is read under a mask of its own."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, STEP, C = 256, 128, 2048


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_three_parts_joined(x_ptr, y_ptr, z_ptr, o_ptr, N: tl.constexpr, STEP: tl.constexpr,
                                                    C: tl.constexpr):
        for start in range(0, N, STEP):
            row, c = start + tl.arange(0, STEP)[:, None], tl.arange(0, 4 * C)[None, :]
            first, second = c < C, (c >= C) & (c < 2 * C)
            x = tl.load(x_ptr + C * row + c, first, other=0.0).to(tl.float32)
            y = tl.load(y_ptr + C * row + (c - C), second, other=0.0).to(tl.float32)
            z = tl.load(z_ptr + 2 * C * row + (c - 2 * C), c >= 2 * C, other=0.0).to(tl.float32)
            tl.store(o_ptr + row + N * c, tl.where(first, x, tl.where(second, y, z)))

    return tile_scratchpad_argument_three_parts_joined


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(N * w, generator=g).to(torch.bfloat16) for k, w in (("x", C), ("y", C), ("z", 2 * C))}


def reference(inputs):
    import torch
    return {"o": torch.cat([inputs[k].view(N, -1) for k in "xyz"], 1).T.reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_three_parts_joined", kernel=kernel,
    signature={**dict.fromkeys(("x_ptr", "y_ptr", "z_ptr", "o_ptr"), "*bf16"),
               **dict.fromkeys(("N", "STEP", "C"), "constexpr")},
    constexprs={"N": N, "STEP": STEP, "C": C},
    args=[*(Arg(k, IN, "bfloat16", (N * w,), SCRATCHPAD, sizes=(N, w), strides=(w, 1), assigned=True)
            for k, w in (("x", C), ("y", C), ("z", 2 * C))),
          Arg("o", OUT, "bfloat16", (N * 4 * C,), SCRATCHPAD, sizes=(N, 4 * C), strides=(1, N), assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
