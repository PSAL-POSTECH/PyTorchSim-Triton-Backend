"""Keys (256 x 640, 10 heads of 64) in the scratchpad, read turned and with no mask 8 heads a step: the second step starts
in the slot's last lane round and has 4. Breaks if the load takes rounds past its slot."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, D, K, B = 10, 64, 256, 8


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_heads_past_the_slot_in_steps(k_ptr, y_ptr, H: tl.constexpr, D: tl.constexpr,
                                                     K: tl.constexpr, B: tl.constexpr):
        d = tl.arange(0, D)[:, None, None, None]
        i = tl.arange(0, 2)[None, :, None, None]
        j = tl.arange(0, B // 2)[None, None, :, None]
        k = tl.arange(0, K)[None, None, None, :]
        for h in range(0, H, B):
            f = h * D + j * 2 * D + i * D + d
            keys = tl.load(k_ptr + f + k * (H * D))
            tl.store(y_ptr + f + k * (H * D), keys, mask=f < H * D)

    return tile_scratchpad_argument_heads_past_the_slot_in_steps


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"k": torch.randn(K, H * D, generator=g).bfloat16()}


def reference(inputs):
    return {"y": inputs["k"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_heads_past_the_slot_in_steps", kernel=kernel,
    signature={"k_ptr": "*bf16", "y_ptr": "*bf16", "H": "constexpr", "D": "constexpr", "K": "constexpr",
               "B": "constexpr"},
    constexprs={"H": H, "D": D, "K": K, "B": B},
    args=[Arg("k", IN, "bfloat16", (K, H * D), SCRATCHPAD), Arg("y", OUT, "bfloat16", (K, H * D))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
