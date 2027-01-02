"""Strips joined with the first rows of the next one: a load whose rows are `y - P + R * z`, so the strip axis starts
inside the position axis's span. Breaks if the layout orders the two axes' bits by step, which no DMA states."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

Z, P, R, C, Y = 8, 33, 3, 256, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def slot_rows_of_axes_that_overlap(x_ptr, e_ptr, out_ptr, Z: tl.constexpr, P: tl.constexpr, R: tl.constexpr,
                                       C: tl.constexpr, Y: tl.constexpr):
        z, y, c = tl.arange(0, Z)[:, None, None], tl.arange(0, Y)[None, :, None], tl.arange(0, C)[None, None, :]
        held = y < P + R
        at = c + C * y + (P + R) * C * z
        x = tl.load(x_ptr + at, held)
        e = tl.load(e_ptr + c + C * (y - P) + R * C * z, (y >= P) & held, other=float("-inf"))
        tl.store(out_ptr + at, tl.maximum(x, e), held)

    return slot_rows_of_axes_that_overlap


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(Z, P + R, C, generator=g).to(torch.bfloat16),
            "e": torch.randn(Z, R, C, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    out = inputs["x"].clone()
    out[:, P:] = torch.maximum(out[:, P:], inputs["e"])
    return {"out": out}


SPEC = KernelSpec(
    name="slot_rows_of_axes_that_overlap", kernel=kernel,
    signature={"x_ptr": "*bf16", "e_ptr": "*bf16", "out_ptr": "*bf16",
               **{n: "constexpr" for n in ("Z", "P", "R", "C", "Y")}},
    constexprs=dict(Z=Z, P=P, R=R, C=C, Y=Y),
    args=[Arg("x", IN, "bfloat16", (Z, P + R, C)),
          Arg("e", IN, "bfloat16", (Z, R, C), SCRATCHPAD, assigned=True),
          Arg("out", OUT, "bfloat16", (Z, P + R, C), SCRATCHPAD, assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
