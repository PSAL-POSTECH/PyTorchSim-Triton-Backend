"""x and y, 256 rows of 5 by 64 in the scratchpad (Arg.memory), whose slots hold the 256 together, joined element by
element in one flat loop over the 1280 rows. Breaks if the axes a tile is cut into are each checked against the slot
alone: 2 rows are always evenly apart, 1280 are not, and row 275 was read as row 0. It is refused."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec
from pytorchsim_triton_compiler.contract.stop import Reason, Stop

S, H, C, B = 256, 5, 64, 2048


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_apart_walked_flat(x_ptr, y_ptr, o_ptr, R: tl.constexpr, C: tl.constexpr,
                                                        B: tl.constexpr):
        z, c, k = tl.arange(0, B)[:, None, None], tl.arange(0, C)[None, :, None], tl.arange(0, 2)[None, None, :]
        x = tl.load(x_ptr + z * C + c, mask=(k < 1) & (z < R), other=0.0)
        y = tl.load(y_ptr + z * C + c, mask=(k >= 1) & (z < R), other=0.0)
        tl.store(o_ptr + z * (2 * C) + c * 2 + k, tl.where(k < 1, x, y), mask=z < R)

    return tile_scratchpad_argument_rows_apart_walked_flat


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(S * H * C, generator=g).to(torch.bfloat16) for k in "xy"}


def reference(inputs):
    import torch
    return {"o": torch.stack([inputs[k] for k in "xy"], 1).reshape(-1)}


ROWS = dict(sizes=(1, S, H, C), strides=(S * H * C, H * C, C, 1))
SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_apart_walked_flat", kernel=kernel,
    signature={**dict.fromkeys(("x_ptr", "y_ptr", "o_ptr"), "*bf16"), **dict.fromkeys("RCB", "constexpr")},
    constexprs={"R": S * H, "C": C, "B": B},
    args=[Arg("x", IN, "bfloat16", (S * H * C,), SCRATCHPAD, **ROWS),
          Arg("y", IN, "bfloat16", (S * H * C,), SCRATCHPAD, **ROWS),
          Arg("o", OUT, "bfloat16", (2 * S * H * C,), SCRATCHPAD, (S * H, 2 * C), (2 * C, 1))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect="refuse", expect_stop=Stop("target-independent", Reason.SCRATCHPAD_ARGUMENT),
    expect_why="the rows of a flat loop over 256 by 5 lie at no step a tile axis",
)
