"""A batched matmul of 300 matrices in windows of 256, the last one's 44: the bound of the matrix dim, B - 256 step, is
known at run time and is no whole number of lanes, over which the scale of the rows, a tensor of 384 matrices, has the
dim in the scratchpad."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT, SCRATCHPAD

B, M, N, K = 300, 4, 2048, 4
WINDOW_Q = 256
SIZES = dict(B=B, M=M, N=N, K=K, BLOCK_Q=256, WINDOW_Q=WINDOW_Q, BLOCK_M=8, BLOCK_N=1024, BLOCK_K=8)


def kernel():
    """Inductor's template of a bmm, with the product of a row and a column of each matrix added."""
    import triton
    import triton.language as tl

    @triton.jit
    def matrix_window_kernel(a_ptr, b_ptr, s_ptr, r_ptr, o_ptr, B: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
                             K: tl.constexpr, BLOCK_Q: tl.constexpr, WINDOW_Q: tl.constexpr, BLOCK_M: tl.constexpr,
                             BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        im, ik, iq = tl.arange(0, BLOCK_M), tl.arange(0, BLOCK_K), tl.arange(0, BLOCK_Q)
        row = im[None, :, None]
        q = (tl.program_id(0) * WINDOW_Q + iq)[:, None, None]
        row_mask, q_mask = row < M, (iq < WINDOW_Q)[:, None, None] & (q < B)
        for step in range(0, tl.cdiv(N, BLOCK_N)):
            n = (step * BLOCK_N + tl.arange(0, BLOCK_N))[None, None, :]
            acc = tl.zeros((BLOCK_Q, BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k_step in range(0, tl.cdiv(K, BLOCK_K)):
                k = ik + k_step * BLOCK_K
                k_mask = ik < K - k_step * BLOCK_K
                a_at = tl.broadcast_to(row + M * k[None, None, :] + M * K * q, [BLOCK_Q, BLOCK_M, BLOCK_K])
                a = tl.load(a_ptr + a_at, mask=k_mask[None, None, :] & row_mask & q_mask, other=0.0)
                b = tl.load(b_ptr + n + N * k[None, :, None] + K * N * q, mask=k_mask[None, :, None] & q_mask,
                            other=0.0)
                acc += tl.dot(a, b, allow_tf32=False)
            mask = row_mask & (n < N) & q_mask
            scale = tl.load(s_ptr + tl.broadcast_to(row + M * q, [BLOCK_Q, BLOCK_M, BLOCK_N]), mask).to(tl.float32)
            bias = tl.load(r_ptr + tl.broadcast_to(n + N * q, [BLOCK_Q, BLOCK_M, BLOCK_N]), mask).to(tl.float32)
            out = acc.to(tl.bfloat16).to(tl.float32) + (scale * bias).to(tl.bfloat16).to(tl.float32)
            tl.store(o_ptr + tl.broadcast_to(n + N * row + M * N * q, [BLOCK_Q, BLOCK_M, BLOCK_N]), out.to(tl.bfloat16),
                     mask)

    return matrix_window_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {x: torch.randn(*shape, generator=g).to(torch.bfloat16)
            for x, shape in {"a": (B, K, M), "b": (B, K, N), "s": (384, M), "r": (B, N)}.items()}


def reference(inputs):
    a, b, s, r = (inputs[x].float() for x in "absr")
    return {"o": ((a.mT @ b).bfloat16() + (s[:B, :, None] * r[:, None, :]).bfloat16()).bfloat16()}


SPEC = KernelSpec(
    name="matrix_window_kernel",
    kernel=kernel,
    signature={**{p: "*bf16" for p in ("a_ptr", "b_ptr", "s_ptr", "r_ptr", "o_ptr")},
               **{c: "constexpr" for c in SIZES}},
    constexprs=SIZES,
    args=[
        Arg("a", IN, "bfloat16", (B, K, M)),
        Arg("b", IN, "bfloat16", (B, K, N)),
        Arg("s", IN, "bfloat16", (384, M), SCRATCHPAD),
        Arg("r", IN, "bfloat16", (B, N)),
        Arg("o", OUT, "bfloat16", (B, M, N)),
    ],
    grid=((B + WINDOW_Q - 1) // WINDOW_Q, 1, 1),
    make_inputs=make_inputs,
    reference=reference,
)
