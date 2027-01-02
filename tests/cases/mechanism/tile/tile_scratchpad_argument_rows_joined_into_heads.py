"""x and y, 64 and 192 rows of 4 heads by 128 in the scratchpad, joined one below the other into a slot that holds each
head's rows together (Arg.sizes), by a tile whose lanes run over all the heads. Breaks if a lane axis that goes through
the heads of a slot is refused, or if its lane rounds are written as rows of one head."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

X, Y, H, C, BLOCK = 64, 192, 4, 128, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_joined_into_heads(x_ptr, y_ptr, o_ptr, X: tl.constexpr, T: tl.constexpr,
                                                       N: tl.constexpr, BLOCK: tl.constexpr):
        c = tl.arange(0, N)[None, :]
        for start in range(0, T, BLOCK):
            row = start + tl.arange(0, BLOCK)[:, None]
            x = tl.load(x_ptr + row * N + c, mask=row < X, other=0.0)
            y = tl.load(y_ptr + (row - X) * N + c, mask=row >= X, other=0.0)
            tl.store(o_ptr + row * N + c, tl.where(row < X, x, y))

    return tile_scratchpad_argument_rows_joined_into_heads


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(m, H * C, generator=g).to(torch.bfloat16) for k, m in (("x", X), ("y", Y))}


def reference(inputs):
    import torch
    return {"o": torch.cat([inputs["x"].view(X, H * C), inputs["y"].view(Y, H * C)]).reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_joined_into_heads", kernel=kernel,
    signature={**dict.fromkeys(("x_ptr", "y_ptr", "o_ptr"), "*bf16"),
               **dict.fromkeys(("X", "T", "N", "BLOCK"), "constexpr")},
    constexprs={"X": X, "T": X + Y, "N": H * C, "BLOCK": BLOCK},
    args=[Arg("x", IN, "bfloat16", (X, H * C), SCRATCHPAD), Arg("y", IN, "bfloat16", (Y, H * C), SCRATCHPAD),
          Arg("o", OUT, "bfloat16", ((X + Y) * H * C,), SCRATCHPAD, sizes=(1, H, X + Y, C),
              strides=((X + Y) * H * C, C, H * C, 1))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
