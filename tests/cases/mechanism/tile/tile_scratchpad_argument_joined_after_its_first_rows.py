"""Columns joined along the lanes, 512 from DRAM and 512 from the scratchpad, the second part from the third row of its
tensor on: it starts before that row."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

A, B, H, SKIPPED = 512, 512, 8, 2


def kernel():
    """Inductor's loop kernel of a concatenation along the last dimension whose second part is a slice."""
    import triton
    import triton.language as tl

    @triton.jit
    def joined_after_rows_kernel(a_ptr, b_ptr, out_ptr, A: tl.constexpr, B: tl.constexpr, SKIPPED: tl.constexpr,
                                 YBLOCK: tl.constexpr, XBLOCK: tl.constexpr):
        y, x = tl.arange(0, YBLOCK)[:, None], tl.arange(0, XBLOCK)[None, :]
        in_a, in_b = x < A, x >= A
        joined = tl.where(in_a, tl.load(a_ptr + x + A * y, in_a, other=0.0),
                          tl.load(b_ptr + B * SKIPPED + x - A + B * y, in_b, other=0.0))
        tl.store(out_ptr + x + (A + B) * y, -joined)

    return joined_after_rows_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {n: torch.randn(rows, columns, generator=g).to(torch.bfloat16)
            for n, rows, columns in (("a", H, A), ("b", H + SKIPPED, B))}


def reference(inputs):
    import torch
    return {"out": -torch.cat([inputs["a"], inputs["b"][SKIPPED:]], -1)}


SPEC = KernelSpec(
    name="joined_after_rows_kernel",
    kernel=kernel,
    signature={**{p: "*bf16" for p in ("a_ptr", "b_ptr", "out_ptr")},
               **{c: "constexpr" for c in ("A", "B", "SKIPPED", "YBLOCK", "XBLOCK")}},
    constexprs=dict(A=A, B=B, SKIPPED=SKIPPED, YBLOCK=H, XBLOCK=A + B),
    args=[Arg("a", IN, "bfloat16", (H, A)),
          Arg("b", IN, "bfloat16", (H + SKIPPED, B), SCRATCHPAD, sizes=(H + SKIPPED, B), strides=(B, 1)),
          Arg("out", OUT, "bfloat16", (H, A + B))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
