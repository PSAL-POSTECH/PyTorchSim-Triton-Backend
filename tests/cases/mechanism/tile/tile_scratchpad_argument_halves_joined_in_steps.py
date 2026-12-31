"""lo and hi, 2 heads of 1024 x 32 each in the scratchpad (Arg.memory) with the 1024 over the lanes, joined along the 32
in steps of 512. Breaks if a tile that starts at a later lane round of the slot's first row is refused."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, H, C, T, B = 1024, 2, 32, 512, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_halves_joined_in_steps(
            lo_ptr, hi_ptr, q_ptr, y_ptr, R: tl.constexpr, H: tl.constexpr, C: tl.constexpr, T: tl.constexpr,
            B: tl.constexpr):
        h = tl.arange(0, H)[None, :, None]
        c = tl.arange(0, B)[None, None, :]
        for r0 in range(0, R, T):
            r = r0 + tl.arange(0, T)[:, None, None]
            at = (h * R + r) * C
            low = tl.load(lo_ptr + at + c, mask=c < C, other=0.0)
            high = tl.load(hi_ptr + at + c - C, mask=(c >= C) & (c < 2 * C), other=0.0)
            out = (r * H + h) * (2 * C) + c
            q = tl.load(q_ptr + out, mask=c < 2 * C, other=0.0)
            tl.store(y_ptr + out, q + tl.where(c < C, low, high), mask=c < 2 * C)

    return tile_scratchpad_argument_halves_joined_in_steps


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"lo": torch.randn(H, R, C, generator=g), "hi": torch.randn(H, R, C, generator=g),
            "q": torch.randn(R, H, 2 * C, generator=g)}


def reference(inputs):
    import torch
    return {"y": inputs["q"] + torch.cat([inputs["lo"], inputs["hi"]], 2).transpose(0, 1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_halves_joined_in_steps", kernel=kernel,
    signature={"lo_ptr": "*fp32", "hi_ptr": "*fp32", "q_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr",
               "H": "constexpr", "C": "constexpr", "T": "constexpr", "B": "constexpr"},
    constexprs={"R": R, "H": H, "C": C, "T": T, "B": B},
    args=[Arg("lo", IN, "float32", (R * H * C,), SCRATCHPAD, (H, R, C), (R * C, C, 1)),
          Arg("hi", IN, "float32", (R * H * C,), SCRATCHPAD, (H, R, C), (R * C, C, 1)),
          Arg("q", IN, "float32", (R, H, 2 * C)), Arg("y", OUT, "float32", (R, H, 2 * C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
