"""Which of two bf16 tensors holds the larger element, compared in f32, chosen as an i64 and stored as an i8, as a max
pool finds its indices. Breaks if the f32 values are counted in as many registers as the i64 ones they choose between,
more than a cast makes of the bf16."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

R, C = 256, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def vectorize_index_of_the_larger(a_ptr, b_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr):
        at = tl.arange(0, R)[:, None] * C + tl.arange(0, C)[None, :]
        a = tl.load(a_ptr + at).to(tl.float32)
        b = tl.load(b_ptr + at).to(tl.float32)
        first, second = tl.full([R, C], 3, tl.int64), tl.full([R, C], 5, tl.int64)
        tl.store(y_ptr + at, tl.where(a > b, first, second).to(tl.int8))

    return vectorize_index_of_the_larger


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(R, C, generator=g).to(torch.bfloat16) for k in ("a", "b")}


def reference(inputs):
    import torch
    return {"y": torch.where(inputs["a"] > inputs["b"], 3, 5).to(torch.int8)}


SPEC = KernelSpec(
    name="vectorize_index_of_the_larger", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "y_ptr": "*i8", "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("a", IN, "bfloat16", (R, C)), Arg("b", IN, "bfloat16", (R, C)), Arg("y", OUT, "int8", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
