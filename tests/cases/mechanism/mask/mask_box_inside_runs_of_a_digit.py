"""Strips of three columns joined to an edge of two, as a folded convolution's: 72 rows of each of four images in a block
of 512, the image the inner digit of the block's lanes and the row the outer, so the box ends inside the runs of both."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

B, R, S, E, C = 4, 72, 3, 2, 24


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def box_inside_runs_of_a_digit_kernel(x_ptr, e_ptr, out_ptr, B: tl.constexpr, R: tl.constexpr, S: tl.constexpr,
                                          E: tl.constexpr, C: tl.constexpr):
        z, s, c = tl.arange(0, 512)[:, None, None], tl.arange(0, 8)[None, :, None], tl.arange(0, 32)[None, None, :]
        held = (z < R * B) & (s < S + E) & (c < C)
        x = tl.load(x_ptr + c + C * (s + S * (z // B)) + R * S * C * (z % B), held & (s < S), other=-float("inf"))
        e = tl.load(e_ptr + (s - S) + E * (z // B) + R * E * c + C * R * E * (z % B), held & (s >= S),
                    other=-float("inf"))
        tl.store(out_ptr + c + C * (s + (S + E) * (z // B)) + R * (S + E) * C * (z % B), tl.maximum(x, e), held)

    return box_inside_runs_of_a_digit_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(B, R, S, C, generator=g).to(torch.bfloat16),
            "e": torch.randn(B, C, R, E, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    return {"out": torch.cat([inputs["x"], inputs["e"].permute(0, 2, 3, 1)], dim=2)}


SPEC = KernelSpec(
    name="box_inside_runs_of_a_digit_kernel",
    kernel=kernel,
    signature={"x_ptr": "*bf16", "e_ptr": "*bf16", "out_ptr": "*bf16",
               **{c: "constexpr" for c in ("B", "R", "S", "E", "C")}},
    constexprs=dict(B=B, R=R, S=S, E=E, C=C),
    args=[Arg("x", IN, "bfloat16", (B, R, S, C), SCRATCHPAD, sizes=(R // 8, 8 * S, B, C),
              strides=(8 * S * C, C, R * S * C, 1), assigned=True),
          Arg("e", IN, "bfloat16", (B, C, R, E), SCRATCHPAD, sizes=(R // 8, 8, E, B, C),
              strides=(8 * E, E, 1, C * R * E, R * E), assigned=True),
          Arg("out", OUT, "bfloat16", (B, R, S + E, C), SCRATCHPAD, sizes=(R // 8, 8, S + E, B, C),
              strides=(8 * (S + E) * C, (S + E) * C, C, R * (S + E) * C, 1), assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
