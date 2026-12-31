"""A @ B in windows of 256 columns of B's 384, one program: the sums of the last window, like the first's from zeros, are
of 128 columns. Breaks if both windows' sums are followed as the one tile of zeros they start from: the dot multiplies
256 columns again."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

M, K, N, BK, BN = 128, 512, 384, 256, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_dot_last_columns_of_a_loop(a_ptr, b_ptr, c_ptr, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                                       BK: tl.constexpr, BN: tl.constexpr):
        rm, rk = tl.arange(0, M), tl.arange(0, BK)
        for n in range(0, tl.cdiv(N, BN)):
            rn = n * BN + tl.arange(0, BN)
            acc = tl.zeros((M, BN), dtype=tl.float32)
            for k in range(0, tl.cdiv(K, BK)):
                a = tl.load(a_ptr + rm[:, None] * K + (k * BK + rk)[None, :])
                b = tl.load(b_ptr + (k * BK + rk)[:, None] * N + (rn % N)[None, :])
                acc += tl.dot(a, b)
            tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc, mask=rn[None, :] < N)

    return ops_dot_last_columns_of_a_loop


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(*s, generator=g).to(torch.bfloat16) for k, s in (("a", (M, K)), ("b", (K, N)))}


def reference(inputs):
    return {"c": inputs["a"].float() @ inputs["b"].float()}


SPEC = KernelSpec(
    name="ops_dot_last_columns_of_a_loop", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*fp32", "M": "constexpr", "K": "constexpr",
               "N": "constexpr", "BK": "constexpr", "BN": "constexpr"},
    constexprs={"M": M, "K": K, "N": N, "BK": BK, "BN": BN},
    args=[Arg("a", IN, "bfloat16", (M, K)), Arg("b", IN, "bfloat16", (K, N)), Arg("c", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-3,
    expect_ir={"2-target-independent.mlir": {"memref<128x128xf32, 1>": 4}},
)
