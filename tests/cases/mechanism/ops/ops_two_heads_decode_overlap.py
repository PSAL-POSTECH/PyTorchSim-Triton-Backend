"""Two heads of a decode attention step in one block, each s = q @ k.T, its row max, exp, row sum and p @ v / l,
step by step as vLLM's ragged paged attention interleaves its heads; they share no tile, so either one's matrix and
cross-lane work may run while the other's waits.

WHAT IT PINS. schedule_mxu_stream keeps the matrix unit's pushes and its pops each in the lowering's order and every
other unit's stream as it is, and interleaves them across the loops between (moved by the buffers they touch): head
B's q @ k.T is pushed before head A's scores are popped, head A's row max before head B's scores are; the values are
unchanged.

WHAT WOULD BREAK IT. A loop or a view taken as a barrier (nothing moves across it), every unit op in one order, a
matmul's pushes held behind the one before's pops, or a loop moved past one that writes what it reads.

torch equivalent: for h in (a, b): p = softmax(q_h @ k_h.t()); o_h = p @ v_h.
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, D = 8, 256, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_two_heads_decode_overlap_kernel(q_ptr, k_ptr, v_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr,
                                            D: tl.constexpr):
        rm, rn, rd = tl.arange(0, M), tl.arange(0, N), tl.arange(0, D)
        qa = tl.load(q_ptr + rm[:, None] * D + rd[None, :])
        qb = tl.load(q_ptr + (M + rm[:, None]) * D + rd[None, :])
        ka = tl.load(k_ptr + rn[:, None] * D + rd[None, :])
        kb = tl.load(k_ptr + (N + rn[:, None]) * D + rd[None, :])
        va = tl.load(v_ptr + rn[:, None] * D + rd[None, :])
        vb = tl.load(v_ptr + (N + rn[:, None]) * D + rd[None, :])
        sa = tl.dot(qa, tl.trans(ka), out_dtype=tl.float32)
        sb = tl.dot(qb, tl.trans(kb), out_dtype=tl.float32)
        pa = tl.exp(sa - tl.max(sa, axis=1)[:, None])
        pb = tl.exp(sb - tl.max(sb, axis=1)[:, None])
        oa = tl.dot(pa.to(tl.bfloat16), va, out_dtype=tl.float32) / tl.sum(pa, axis=1)[:, None]
        ob = tl.dot(pb.to(tl.bfloat16), vb, out_dtype=tl.float32) / tl.sum(pb, axis=1)[:, None]
        tl.store(o_ptr + rm[:, None] * D + rd[None, :], oa)
        tl.store(o_ptr + (M + rm[:, None]) * D + rd[None, :], ob)

    return ops_two_heads_decode_overlap_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"q": (torch.randn(2 * M, D, generator=g) / 8).to(torch.bfloat16),
            "k": torch.randn(2 * N, D, generator=g).to(torch.bfloat16),
            "v": torch.randn(2 * N, D, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    q, k, v = (inputs[x].float() for x in ("q", "k", "v"))
    out = []
    for h in range(2):
        s = q[h * M:(h + 1) * M] @ k[h * N:(h + 1) * N].t()
        p = torch.exp(s - s.max(dim=1, keepdim=True).values)
        out.append((p.to(torch.bfloat16).float() @ v[h * N:(h + 1) * N]) / p.sum(dim=1, keepdim=True))
    return {"o": torch.cat(out)}


SPEC = KernelSpec(
    name="ops_two_heads_decode_overlap_kernel", kernel=kernel,
    signature={"q_ptr": "*bf16", "k_ptr": "*bf16", "v_ptr": "*bf16", "o_ptr": "*fp32",
               "M": "constexpr", "N": "constexpr", "D": "constexpr"},
    constexprs={"M": M, "N": N, "D": D},
    args=[Arg("q", IN, "bfloat16", (2 * M, D)), Arg("k", IN, "bfloat16", (2 * N, D)),
          Arg("v", IN, "bfloat16", (2 * N, D)), Arg("o", OUT, "float32", (2 * M, D))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-2, atol=1e-2,
    expect="pass",
)
