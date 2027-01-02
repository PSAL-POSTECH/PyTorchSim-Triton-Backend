"""The scores of 3 heads, 256 queries by 77 keys of 64, all three tensors in the scratchpad with the queries, or the keys,
over the lanes: the batched dot makes its product with the queries there, as its slot has it."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, M, N, K = 3, 256, 77, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def batched_dot_turned_kernel(a_ptr, b_ptr, c_ptr, H: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
                                  K: tl.constexpr, BH: tl.constexpr, BN: tl.constexpr):
        h = tl.arange(0, BH)[:, None, None]
        m = tl.arange(0, M)[None, :, None]
        n = tl.arange(0, BN)[None, None, :]
        k = tl.arange(0, K)
        a = tl.load(a_ptr + m * (H * K) + h * K + k[None, None, :], mask=h < H, other=0.0)
        b = tl.load(b_ptr + n * (H * K) + h * K + k[None, :, None], mask=(h < H) & (n < N), other=0.0)
        c = tl.dot(a, b, tl.zeros((BH, M, BN), dtype=tl.float32))
        tl.store(c_ptr + h * (M * N) + m * N + n, c.to(tl.bfloat16), mask=(h < H) & (n < N))

    return batched_dot_turned_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(M, H, K, generator=g).bfloat16(), "b": torch.randn(N, H, K, generator=g).bfloat16()}


def reference(inputs):
    a, b = (inputs[name].float().transpose(0, 1) for name in ("a", "b"))
    return {"c": (a @ b.mT).bfloat16()}


SPEC = KernelSpec(
    name="batched_dot_turned_kernel", kernel=kernel,
    signature={**{p: "*bf16" for p in ("a_ptr", "b_ptr", "c_ptr")},
               **{c: "constexpr" for c in ("H", "M", "N", "K", "BH", "BN")}},
    constexprs=dict(H=H, M=M, N=N, K=K, BH=4, BN=128),
    args=[Arg("a", IN, "bfloat16", (M, H, K), SCRATCHPAD, sizes=(H, K, M), strides=(K, 1, H * K), assigned=True),
          Arg("b", IN, "bfloat16", (N, H, K), SCRATCHPAD, sizes=(H, K, N), strides=(K, 1, H * K), assigned=True),
          Arg("c", OUT, "bfloat16", (H, M, N), SCRATCHPAD, sizes=(H, N, M), strides=(M * N, 1, N), assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=1e-1,
)
