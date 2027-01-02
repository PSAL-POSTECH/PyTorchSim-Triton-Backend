"""256 products of 4 x 4 by 4 x 4096, each row then scaled by its element of a 256 x 4 tensor in the scratchpad, which
the kernel loads through an address repeated along the 4096: the columns stay over the lanes, the element goes to all."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

Q, M, N, K = 256, 4, 4096, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def repeated_scratchpad_operand_kernel(a_ptr, b_ptr, s_ptr, c_ptr, Q: tl.constexpr, M: tl.constexpr,
                                           N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
        q = tl.arange(0, Q)[:, None, None]
        m = tl.arange(0, BM)[None, :, None]
        n = tl.arange(0, N)[None, None, :]
        k = tl.arange(0, BK)
        a = tl.load(a_ptr + q * (M * K) + m * K + k[None, None, :], mask=(m < M) & (k[None, None, :] < K), other=0.0)
        b = tl.load(b_ptr + q * (K * N) + k[None, :, None] * N + n, mask=k[None, :, None] < K, other=0.0)
        c = tl.dot(a, b, tl.zeros((Q, BM, N), dtype=tl.float32))
        mask = (m < M) & (n < N) & (q < Q)
        s = tl.load(s_ptr + tl.broadcast_to(q * M + m, [Q, BM, N]), mask)
        tl.store(c_ptr + q * (M * N) + m * N + n, (c * s.to(tl.float32)).to(tl.bfloat16), mask=mask)

    return repeated_scratchpad_operand_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {name: torch.randn(*shape, generator=g).bfloat16()
            for name, shape in (("a", (Q, M, K)), ("b", (Q, K, N)), ("s", (Q, M)))}


def reference(inputs):
    a, b, s = (inputs[name].float() for name in ("a", "b", "s"))
    return {"c": ((a @ b) * s[..., None]).bfloat16()}


SPEC = KernelSpec(
    name="repeated_scratchpad_operand_kernel", kernel=kernel,
    signature={**{p: "*bf16" for p in ("a_ptr", "b_ptr", "s_ptr", "c_ptr")},
               **{c: "constexpr" for c in ("Q", "M", "N", "K", "BM", "BK")}},
    constexprs=dict(Q=Q, M=M, N=N, K=K, BM=8, BK=8),
    args=[Arg("a", IN, "bfloat16", (Q, M, K)), Arg("b", IN, "bfloat16", (Q, K, N)),
          Arg("s", IN, "bfloat16", (Q, M), SCRATCHPAD, sizes=(Q, M), strides=(M, 1), assigned=True),
          Arg("c", OUT, "bfloat16", (Q, M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=1e-1,
)
