"""Each head's row of x summed and written for both of the heads that read it, as repeat_kv repeats a head before a sum:
the repeated elements are summed once and the sum is broadcast. Breaks if the repeats are elements of the reduction."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

B, H, N, C = 256, 4, 2, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_repeated_heads_once(x_ptr, y_ptr, B: tl.constexpr, H: tl.constexpr, N: tl.constexpr, C: tl.constexpr):
        b, h = tl.arange(0, B)[:, None, None, None], tl.arange(0, H)[None, :, None, None]
        n, c = tl.arange(0, N)[None, None, :, None], tl.arange(0, C)[None, None, None, :]
        x = tl.load(x_ptr + (b * H + h) * C + c)
        total = tl.sum(tl.broadcast_to(x * x, [B, H, N, C]), 3)
        tl.store(y_ptr + (b * H + h) * N + n, total[:, :, :, None])

    return reduce_repeated_heads_once


def make_inputs(torch, seed=0):
    return {"x": torch.randn(B, H, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"].square().sum(-1)[:, :, None].expand(B, H, N).contiguous()}


SPEC = KernelSpec(
    name="reduce_repeated_heads_once", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "B": "constexpr", "H": "constexpr", "N": "constexpr",
               "C": "constexpr"},
    constexprs={"B": B, "H": H, "N": N, "C": C},
    args=[Arg("x", IN, "float32", (B, H, C)), Arg("y", OUT, "float32", (B, H, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-5, atol=1e-5,
)
