"""Each head's row of x repeated along the axis the sum goes over, and along one it keeps: every repeat along the first
counts in the sum, those along the second are summed once. Breaks if the repeats of the reduced axis are dropped."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

B, N, C = 256, 2, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_repeats_along_its_axis(x_ptr, y_ptr, B: tl.constexpr, N: tl.constexpr, C: tl.constexpr):
        b, n = tl.arange(0, B)[:, None, None], tl.arange(0, N)[None, :, None]
        x = tl.load(x_ptr + b)
        total = tl.sum(tl.broadcast_to(x * x, [B, N, C]), 2)
        tl.store(y_ptr + b * N + n, total[:, :, None])

    return reduce_repeats_along_its_axis


def make_inputs(torch, seed=0):
    return {"x": torch.randn(B, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": (inputs["x"].square() * C)[:, None].expand(B, N).contiguous()}


SPEC = KernelSpec(
    name="reduce_repeats_along_its_axis", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "B": "constexpr", "N": "constexpr", "C": "constexpr"},
    constexprs={"B": B, "N": N, "C": C},
    args=[Arg("x", IN, "float32", (B,)), Arg("y", OUT, "float32", (B, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-5, atol=1e-5,
)
