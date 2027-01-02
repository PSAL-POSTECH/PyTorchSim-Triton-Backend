"""A dot by broadcast loads: 64 rows of a by 384 columns of b, 512 elements deep, 40 a step of the loop, both in the
scratchpad (Arg.sizes) and b with its columns over the lanes: the product is made there, and only a crosses onto them.
Breaks if the lanes of a slot read through a broadcast are not seen: the whole product is then made with the reduced
axis over the lanes and transposed."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, K, BK, STEP = 64, 384, 512, 64, 40


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_product_of_broadcast_scratchpad_arguments(a_ptr, b_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr,
                                                         K: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr,
                                                         STEP: tl.constexpr):
        r, c = tl.arange(0, R)[:, None, None], tl.arange(0, BC)[None, :, None]
        total = tl.zeros([R, BC, BK], tl.float32)
        for k0 in range(0, K, STEP):
            k = k0 + tl.arange(0, BK)[None, None, :]
            deep = (k < K) & (k < k0 + STEP)
            a = tl.load(a_ptr + r * K + k, mask=deep, other=0.0).to(tl.float32)
            b = tl.load(b_ptr + c * K + k, mask=deep & (c < C), other=0.0).to(tl.float32)
            total = tl.where(deep & (c < C), total + a * b, total)
        at = tl.arange(0, R)[:, None] * C + tl.arange(0, BC)[None, :]
        tl.store(y_ptr + at, tl.sum(total, axis=2), mask=tl.arange(0, BC)[None, :] < C)

    return reduce_product_of_broadcast_scratchpad_arguments


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(R, K, generator=g).to(torch.bfloat16),
            "b": torch.randn(C * K, generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"y": inputs["a"].float() @ inputs["b"].float().reshape(C, K).T}


SPEC = KernelSpec(
    name="reduce_product_of_broadcast_scratchpad_arguments", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr",
               "K": "constexpr", "BC": "constexpr", "BK": "constexpr", "STEP": "constexpr"},
    constexprs={"R": R, "C": C, "K": K, "BC": 512, "BK": BK, "STEP": STEP},
    args=[Arg("a", IN, "bfloat16", (R, K), SCRATCHPAD),
          Arg("b", IN, "bfloat16", (C * K,), SCRATCHPAD, sizes=(K, C), strides=(1, K), assigned=True),
          Arg("y", OUT, "float32", (R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-4,
)
