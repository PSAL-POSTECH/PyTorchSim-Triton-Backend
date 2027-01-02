"""lo and hi, 3 heads of 1024 x 32 each in the scratchpad with the 1024 over the lanes, joined along the 32 a head at a
time from the second on. Breaks if the later half is refused where its tile starts past the slot's first element."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, R, C = 3, 1024, 32


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_later_half_of_later_heads(lo_ptr, hi_ptr, y_ptr, H: tl.constexpr, R: tl.constexpr,
                                                           C: tl.constexpr):
        r = tl.arange(0, R)[:, None]
        c = tl.arange(0, 2 * C)[None, :]
        for h in range(1, H):
            at = h * R * C + r * C + c
            low = tl.load(lo_ptr + at, mask=c < C, other=float("-inf"))
            high = tl.load(hi_ptr + at - C, mask=c >= C, other=float("-inf"))
            tl.store(y_ptr + ((h - 1) * R + r) * 2 * C + c, tl.maximum(low, high))

    return tile_scratchpad_argument_later_half_of_later_heads


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"lo": torch.randn(H, R, C, generator=g).bfloat16(), "hi": torch.randn(H, R, C, generator=g).bfloat16()}


def reference(inputs):
    import torch
    return {"y": torch.cat([inputs["lo"], inputs["hi"]], 2)[1:]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_later_half_of_later_heads", kernel=kernel,
    signature={"lo_ptr": "*bf16", "hi_ptr": "*bf16", "y_ptr": "*bf16", "H": "constexpr", "R": "constexpr",
               "C": "constexpr"},
    constexprs={"H": H, "R": R, "C": C},
    args=[Arg("lo", IN, "bfloat16", (H * R * C,), SCRATCHPAD, sizes=(H, C, R), strides=(R * C, 1, C), assigned=True),
          Arg("hi", IN, "bfloat16", (H * R * C,), SCRATCHPAD, sizes=(H, C, R), strides=(R * C, 1, C), assigned=True),
          Arg("y", OUT, "bfloat16", (H - 1, R, 2 * C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
