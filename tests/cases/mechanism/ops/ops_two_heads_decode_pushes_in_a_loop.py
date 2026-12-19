"""Two heads of a decode attention step in one block, each over a 2048-token KV tile: s = q @ k.T, its row max, exp,
row sum and p @ v / l, as vLLM's ragged paged attention steps its heads over one KV block. The lowering pushes each
q @ k.T's weights in a loop, one matmul's pushes and nothing else in it, as it does for a ragged paged attention block.

WHAT IT PINS. schedule_mxu_stream takes a loop of one matmul's matrix unit ops as that matmul's: head B's q @ k.T,
loop and all, is pushed before head A's scores are popped; each unit's stream stays the lowering's.

WHAT WOULD BREAK IT. A loop of matrix unit ops taken as a barrier (head B's pushes held behind head A's pops), or a
loop that pops, or issues for two matmuls, moved as one matmul's.

torch equivalent: for h in (a, b): p = softmax(q_h @ k_h.t()); o_h = p @ v_h.
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, D = 8, 2048, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_two_heads_decode_pushes_in_a_loop_kernel(q_ptr, k_ptr, v_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr,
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

    return ops_two_heads_decode_pushes_in_a_loop_kernel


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
    name="ops_two_heads_decode_pushes_in_a_loop_kernel", kernel=kernel,
    signature={"q_ptr": "*bf16", "k_ptr": "*bf16", "v_ptr": "*bf16", "o_ptr": "*fp32",
               "M": "constexpr", "N": "constexpr", "D": "constexpr"},
    constexprs={"M": M, "N": N, "D": D},
    args=[Arg("q", IN, "bfloat16", (2 * M, D)), Arg("k", IN, "bfloat16", (2 * N, D)),
          Arg("v", IN, "bfloat16", (2 * N, D)), Arg("o", OUT, "float32", (2 * M, D))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-2, atol=1e-2,
    expect="pass",
)
