"""Four tensors joined along the lanes and the columns, in a loop over windows of columns: the lower two start some lane rounds
into the block, and each window of them at its own column."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

A, B, C, D = 512, 256, 448, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def joined_both_ways_kernel(a_ptr, b_ptr, c_ptr, d_ptr, out_ptr, A: tl.constexpr, R: tl.constexpr, C: tl.constexpr,
                                D: tl.constexpr):
        y = tl.arange(0, 1024)[:, None]
        for first in range(0, C + D, 176):
            at = tl.arange(0, 256)[None, :]
            x = first + at
            inside = (at < 176) & (x < C + D) & (y < R)
            upper, left = y < A, x < C
            a = tl.load(a_ptr + C * y + x, left & upper & inside, other=0.0)
            b = tl.load(b_ptr + D * y + x - C, (x >= C) & upper & inside, other=0.0)
            c = tl.load(c_ptr + C * (y - A) + x, left & (y >= A) & inside, other=0.0)
            d = tl.load(d_ptr + D * (y - A) + x - C, (x >= C) & (y >= A) & inside, other=0.0)
            tl.store(out_ptr + (C + D) * y + x, tl.where(upper, tl.where(left, a, b), tl.where(left, c, d)), inside)

    return joined_both_ways_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {name: torch.randn(shape, generator=g).bfloat16()
            for name, shape in (("a", (A, C)), ("b", (A, D)), ("c", (B, C)), ("d", (B, D)))}


def reference(inputs):
    import torch
    a, b, c, d = (inputs[name] for name in "abcd")
    return {"out": torch.cat([torch.cat([a, b], 1), torch.cat([c, d], 1)], 0)}


def _part(name, rows, columns):
    return Arg(name, IN, "bfloat16", (rows * columns,), SCRATCHPAD, sizes=(columns, rows), strides=(1, columns),
               assigned=True, readers=({"loops": [[rows, columns], [columns, 1]], "reduced": []},))


SPEC = KernelSpec(
    name="joined_both_ways_kernel",
    kernel=kernel,
    signature={**{f"{p}_ptr": "*bf16" for p in ("a", "b", "c", "d", "out")}, **{c: "constexpr" for c in "ARCD"}},
    constexprs=dict(A=A, R=A + B, C=C, D=D),
    args=[_part("a", A, C), _part("b", A, D), _part("c", B, C), _part("d", B, D),
          Arg("out", OUT, "bfloat16", ((A + B) * (C + D),))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
