"""x and y, 512 and 256 rows of 256 in the scratchpad, read one below the other into 768 rows, 384 a program: the
second program's tile starts before y and ends past it. Breaks if y's rows are bounded from the tile's first row and
not from y's, so its last ones are read as the pad."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

X, Y, N, M, BLOCK = 512, 256, 256, 384, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_few_rows_joined_by_programs(x_ptr, y_ptr, o_ptr, X: tl.constexpr, N: tl.constexpr,
                                                        M: tl.constexpr, BLOCK: tl.constexpr):
        row, c = tl.program_id(0) * M + tl.arange(0, BLOCK)[:, None], tl.arange(0, N)[None, :]
        live = tl.arange(0, BLOCK)[:, None] < M
        x = tl.load(x_ptr + row * N + c, mask=live & (row < X), other=0.0)
        y = tl.load(y_ptr + (row - X) * N + c, mask=live & (row >= X), other=0.0)
        tl.store(o_ptr + row * N + c, tl.where(row < X, x, y), mask=live)

    return tile_scratchpad_argument_few_rows_joined_by_programs


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(m, N, generator=g).to(torch.bfloat16) for k, m in (("x", X), ("y", Y))}


def reference(inputs):
    import torch
    return {"o": torch.cat([inputs["x"].view(X, N), inputs["y"].view(Y, N)]).reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_few_rows_joined_by_programs", kernel=kernel,
    signature={**dict.fromkeys(("x_ptr", "y_ptr", "o_ptr"), "*bf16"),
               **dict.fromkeys(("X", "N", "M", "BLOCK"), "constexpr")},
    constexprs={"X": X, "N": N, "M": M, "BLOCK": BLOCK},
    args=[Arg("x", IN, "bfloat16", (X, N), SCRATCHPAD), Arg("y", IN, "bfloat16", (Y, N), SCRATCHPAD),
          Arg("o", OUT, "bfloat16", (X + Y, N))],
    grid=((X + Y) // M,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
