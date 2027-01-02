"""Pairs joined along the rows, 512 from DRAM and 4096 from the scratchpad, where the rows lie over the lanes, in a tile of
8192 rows by 3 of 6 heads by 64: its lane rounds go on past the 32 the scratchpad's tensor has, and stay one axis."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

A, B, H, X = 512, 4096, 6, 64
PAIRS = 2 * X


def kernel():
    """Inductor's loop kernel of the two halves of joined pairs, one negated, its rows' block padded."""
    import triton
    import triton.language as tl

    @triton.jit
    def joined_rounds_kernel(a_ptr, b_ptr, first_ptr, second_ptr, A: tl.constexpr, B: tl.constexpr, H: tl.constexpr,
                             X: tl.constexpr, ZBLOCK: tl.constexpr, YBLOCK: tl.constexpr):
        z = tl.arange(0, ZBLOCK)[:, None, None]
        zmask = z < A + B
        for yoffset in range(0, H, 3):
            y = yoffset + tl.arange(0, YBLOCK)[None, :, None]
            ymask = tl.arange(0, YBLOCK)[None, :, None] < 3
            x = tl.arange(0, X)[None, None, :]
            at = 2 * x + 2 * X * y
            row = 2 * X * H
            in_a, in_b = z < A, z >= A
            first = tl.where(in_a, tl.load(a_ptr + at + row * z, in_a & ymask & zmask, other=0.0),
                             tl.load(b_ptr + at + row * (z - A), in_b & ymask & zmask, other=0.0))
            second = tl.where(in_a, tl.load(a_ptr + 1 + at + row * z, in_a & ymask & zmask, other=0.0),
                              tl.load(b_ptr + 1 + at + row * (z - A), in_b & ymask & zmask, other=0.0))
            to = x + X * y + X * H * z
            tl.store(first_ptr + to, first, ymask & zmask)
            tl.store(second_ptr + to, -second, ymask & zmask)

    return joined_rounds_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {n: torch.randn(rows, H, X, 2, generator=g).to(torch.bfloat16) for n, rows in (("a", A), ("b", B))}


def reference(inputs):
    import torch
    first, second = torch.cat([inputs["a"], inputs["b"]]).unbind(-1)
    return {"first": first.contiguous(), "second": -second}


SPEC = KernelSpec(
    name="joined_rounds_kernel",
    kernel=kernel,
    signature={**{p: "*bf16" for p in ("a_ptr", "b_ptr", "first_ptr", "second_ptr")},
               **{c: "constexpr" for c in ("A", "B", "H", "X", "ZBLOCK", "YBLOCK")}},
    constexprs=dict(A=A, B=B, H=H, X=X, ZBLOCK=8192, YBLOCK=4),
    args=[Arg("a", IN, "bfloat16", (A, H, X, 2)),
          Arg("b", IN, "bfloat16", (B, H, X, 2), SCRATCHPAD, sizes=(2, H, X, B), strides=(1, PAIRS, 2, PAIRS * H),
              assigned=True),
          Arg("first", OUT, "bfloat16", (A + B, H, X), SCRATCHPAD, sizes=(H, X, A + B), strides=(X, 1, X * H),
              assigned=True),
          Arg("second", OUT, "bfloat16", (A + B, H, X))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
