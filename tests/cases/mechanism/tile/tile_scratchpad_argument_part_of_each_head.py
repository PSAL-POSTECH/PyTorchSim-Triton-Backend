"""Heads (64 x 4096, 16 of 256) in the scratchpad, of which columns 64 to 256 are read 8 heads a step. Breaks if a tile
off lane 0 is refused for a head that starts inside a row."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, D, K, B, F = 16, 256, 64, 8, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_part_of_each_head(k_ptr, y_ptr, H: tl.constexpr, D: tl.constexpr, K: tl.constexpr,
                                                   B: tl.constexpr, F: tl.constexpr):
        k = tl.arange(0, K)[None, :, None]
        d = tl.arange(0, D)[None, None, :]
        for h in range(0, H, B):
            i = h + tl.arange(0, B)[:, None, None]
            part = tl.load(k_ptr + F + d + D * i + H * D * k, mask=d < D - F)
            tl.store(y_ptr + d + (D - F) * k + (D - F) * K * i, part, mask=d < D - F)

    return tile_scratchpad_argument_part_of_each_head


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"k": torch.randn(K, H * D, generator=g).bfloat16()}


def reference(inputs):
    return {"y": inputs["k"].view(K, H, D)[..., F:].permute(1, 0, 2)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_part_of_each_head", kernel=kernel,
    signature={"k_ptr": "*bf16", "y_ptr": "*bf16", "H": "constexpr", "D": "constexpr", "K": "constexpr",
               "B": "constexpr", "F": "constexpr"},
    constexprs={"H": H, "D": D, "K": K, "B": B, "F": F},
    args=[Arg("k", IN, "bfloat16", (K, H * D), SCRATCHPAD), Arg("y", OUT, "bfloat16", (H, K, D - F))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
