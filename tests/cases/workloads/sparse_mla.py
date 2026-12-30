"""One step of DeepSeek-V4's SparseMLA as vLLM TPU runs it (tpu-inference kernels/experimental/deepseek_v4/core_attention/
sparse_mla.py, _attention_kernel): every query token attends to the K latent entries gathered for it, whose 8-bit floats
take a scale for every 64 of them, and goes on with the softmax state (max, sum, accumulator) the sliding window left.

One program of four tokens at the kernel's own sizes: 64 heads, 512 entries of 448 + 64 dims. The entries' codes are in
DRAM and everything else in the scratchpad, where the TPU has them in the first call of a long prefill: the counts and
the token range are read by scalar instructions, and an entry's last 64 dims lie on lanes 0 to 63, not on those after
its first 448. One token attends to all of its entries, one to a part of them, one to one, and one to none.

torch equivalent: s = q @ kv.T * scale over the first n entries; m2 = max(m, s.max(-1)); p = exp(s - m2); e = exp(m - m2);
o = (e * acc + p @ kv) / (e * l + p.sum(-1) + exp(sink - m2))."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec  # noqa: E402

B, LB, H, D, DN, K, LANES = 4, 2, 64, 512, 448, 512, 128
NW, RW, SM = D, LANES, D ** -0.5
COUNT = (512, 300, 1, 0)


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def load_bkv(code, e8, rope, expand, n, rd, rk, DN: tl.constexpr):
        """The first n entries of a token in bf16: its E4M3 codes times their E8M0 scales, which Triton has no type of (the
        code is the exponent, 0 is 2 ** -127 and 255 a NaN), then its last dims; zeros behind them."""
        nope = code.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
        e = e8.to(tl.int32)
        scale = tl.where(e == 255, 0x7FC00000, tl.where(e == 0, 0x00400000, e << 23)).to(tl.float32, bitcast=True)
        nope = nope * tl.dot(scale.to(tl.bfloat16), expand, out_dtype=tl.float32).to(tl.bfloat16)
        rope = tl.broadcast_to(rope[:, None, :], (rk.shape[0], rd.shape[0] // rope.shape[1], rope.shape[1]))
        kv = tl.where((rd < DN)[None, :], nope, tl.reshape(rope, (rk.shape[0], rd.shape[0])))
        return tl.where((rk < n)[:, None], kv, 0.0)

    @triton.jit
    def qk_softmax(q, kv, n, m_prev, l_prev, sinks, rk, SM: tl.constexpr):
        s = tl.dot(q, tl.trans(kv), out_dtype=tl.float32) * SM
        s = tl.where((rk < n)[None, :], s, -3.4028234663852886e38)
        m = tl.maximum(m_prev, tl.max(s, axis=1))
        p, e = tl.exp(s - m[:, None]), tl.exp(m_prev - m)
        return p, e, e * l_prev + tl.sum(p, axis=1) + tl.exp(sinks - m)

    @triton.jit
    def pv(p, kv, e, acc_prev, l):
        acc = e[:, None] * acc_prev.to(tl.float32) + tl.dot(p.to(tl.bfloat16), kv, out_dtype=tl.float32)
        return (acc * (1.0 / l)[:, None]).to(tl.bfloat16)

    @triton.jit
    def sparse_mla_kernel(q_ptr, acc_ptr, l_ptr, m_ptr, nope_ptr, rope_ptr, sink_ptr, cnt_ptr, seq_ptr, o_ptr,
                          B: tl.constexpr, LB: tl.constexpr, H: tl.constexpr, D: tl.constexpr, DN: tl.constexpr,
                          K: tl.constexpr, NW: tl.constexpr, RW: tl.constexpr, LANES: tl.constexpr, SM: tl.constexpr):
        """The B = 2 ** LB query tokens from seq[0] + program_id * B on, cnt[t] entries of each real. A row of nope is DN
        codes, then 8 scales; one of rope RW columns, turned so that its first D - DN follow the DN of nope."""
        r0 = tl.program_id(0) * B
        t0 = tl.load(seq_ptr) + r0
        rb, rh, rd, rk = tl.arange(0, B), tl.arange(0, H), tl.arange(0, D), tl.arange(0, K)
        r8, rw = tl.arange(0, 8), tl.arange(0, RW)
        row = ((r0 + rb).to(tl.int64)[:, None] * K + rk[None, :])[:, :, None]
        head = ((t0 + rb)[:, None] * H + rh[None, :])[:, :, None]
        batch = (tl.load(q_ptr + head * D + rd[None, None, :]), tl.load(acc_ptr + head * D + rd[None, None, :]),
                 tl.load(nope_ptr + row * NW + rd[None, None, :]), tl.load(nope_ptr + row * NW + DN + r8[None, None, :]),
                 tl.load(rope_ptr + row * RW + ((rw + RW - DN % RW) % RW)[None, None, :]))
        # each cut into its tokens' tiles: the columns over the lanes, a lane's rows one column after another and the token
        # outermost, so that a cut moves nothing
        of = ()
        for x in tl.static_range(5):
            cut = (batch[x],)
            for s in tl.static_range(LB):
                halves = ()
                for i in tl.static_range(1 << s):
                    if s + 1 < LB:
                        if x > 2:
                            y = tl.permute(tl.reshape(cut[i], (2, B >> (s + 1), K, batch[x].shape[2])), (1, 2, 3, 0))
                            a, z = tl.split(layout_constraint(y, lane_layout((2, 1, 0, 3))))
                        else:
                            y = tl.permute(tl.reshape(cut[i], (2, B >> (s + 1), batch[x].shape[1], D // LANES, LANES)), (1, 2, 3, 4, 0))
                            a, z = tl.split(layout_constraint(y, lane_layout((3, 1, 2, 0, 4))))
                    else:
                        if x > 2:
                            y = tl.permute(tl.reshape(cut[i], (2, K, batch[x].shape[2])), (1, 2, 0))
                            a, z = tl.split(layout_constraint(y, lane_layout((1, 0, 2))))
                        else:
                            y = tl.permute(tl.reshape(cut[i], (2, batch[x].shape[1], D // LANES, LANES)), (1, 2, 3, 0))
                            a, z = tl.split(layout_constraint(y, lane_layout((2, 0, 1, 3))))
                    halves = halves + (a, z)
                cut = halves
            tiles = ()
            for i in tl.static_range(B):
                tiles = tiles + (tl.reshape(cut[i], (batch[x].shape[1], batch[x].shape[2])),)
            of = of + (tiles,)
        qs, accs, codes, e8s, ropes = of
        sinks = tl.load(sink_ptr + rh)
        expand = (r8[:, None] == (rd // 64)[None, :]).to(tl.bfloat16)
        ps, kvs, es, ls, outs = (), (), (), (), ()
        for b in tl.static_range(B):
            t = t0 + b
            n = tl.load(cnt_ptr + t)
            kv, q = load_bkv(codes[b], e8s[b], ropes[b], expand, n, rd, rk, DN), qs[b]
            if b > 1:       # the TPU's order: a token's queries are taken once the output two before is there
                q = tl.where(outs[b - 2] == float("inf"), outs[b - 2], q)
            p, e, l = qk_softmax(q, kv, n, tl.load(m_ptr + t * LANES + rh), tl.load(l_ptr + t * LANES + rh), sinks, rk, SM)
            if b > 0:
                out = pv(ps[b - 1], kvs[b - 1], es[b - 1], accs[b - 1], ls[b - 1])
                tl.store(o_ptr + ((t - 1) * H + rh)[:, None] * D + rd[None, :], out)
                outs = outs + (out,)
            ps, kvs, es, ls = ps + (p,), kvs + (kv,), es + (e,), ls + (l,)
        out = pv(ps[B - 1], kvs[B - 1], es[B - 1], accs[B - 1], ls[B - 1])
        tl.store(o_ptr + ((t0 + B - 1) * H + rh)[:, None] * D + rd[None, :], out)

    return sparse_mla_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=g)
    codes = torch.empty(B, K, NW, dtype=torch.uint8)
    codes[:, :, :DN] = rand(B, K, DN).to(torch.float8_e4m3fn).view(torch.uint8)
    codes[:, :, DN:] = torch.randint(125, 129, (B, K, NW - DN), generator=g).to(torch.uint8)    # 2 ** -2 to 2 ** 1
    return {"q": rand(B, H, D).to(torch.bfloat16), "acc": rand(B, H, D).to(torch.bfloat16),
            "l": rand(B, LANES).abs() + 1.0, "m": rand(B, LANES), "nope": codes, "rope": rand(B, K, RW).to(torch.bfloat16),
            "sink": rand(H), "cnt": torch.tensor(COUNT, dtype=torch.int32), "seq": torch.tensor([0, B], dtype=torch.int32)}


def reference(inputs):
    import torch
    codes, out = inputs["nope"].reshape(B, K, NW), torch.empty(B, H, D)
    scale = torch.exp2(codes[:, :, DN:DN + 7].float() - 127).repeat_interleave(64, dim=2)
    nope = codes[:, :, :DN].contiguous().view(torch.float8_e4m3fn).float() * scale
    kv = torch.cat([nope, inputs["rope"].reshape(B, K, RW)[:, :, :D - DN].float()], dim=2)
    for t, n in enumerate(COUNT):
        m, l = inputs["m"].reshape(B, LANES)[t, :H], inputs["l"].reshape(B, LANES)[t, :H]
        s = inputs["q"].reshape(B, H, D)[t].float() @ kv[t, :n].T * SM
        top = torch.cat([m[:, None], s], dim=1).amax(1)
        p, e = torch.exp(s - top[:, None]), torch.exp(m - top)
        acc = e[:, None] * inputs["acc"].reshape(B, H, D)[t].float() + p @ kv[t, :n]
        out[t] = acc / (e * l + p.sum(1) + torch.exp(inputs["sink"] - top))[:, None]
    return {"o": out.to(torch.bfloat16)}


CONSTEXPRS = {"B": B, "LB": LB, "H": H, "D": D, "DN": DN, "K": K, "NW": NW, "RW": RW, "LANES": LANES, "SM": SM}
SPEC = KernelSpec(
    name="sparse_mla_kernel", kernel=kernel,
    signature=dict(q_ptr="*bf16", acc_ptr="*bf16", l_ptr="*fp32", m_ptr="*fp32", nope_ptr="*u8", rope_ptr="*bf16",
                   sink_ptr="*fp32", cnt_ptr="*i32", seq_ptr="*i32", o_ptr="*bf16", **{n: "constexpr" for n in CONSTEXPRS}),
    constexprs=CONSTEXPRS,
    args=[Arg("q", IN, "bfloat16", (B, H, D), SCRATCHPAD), Arg("acc", IN, "bfloat16", (B, H, D), SCRATCHPAD),
          Arg("l", IN, "float32", (B, LANES), SCRATCHPAD), Arg("m", IN, "float32", (B, LANES), SCRATCHPAD),
          Arg("nope", IN, "uint8", (B, K, NW)), Arg("rope", IN, "bfloat16", (B, K, RW), SCRATCHPAD),
          Arg("sink", IN, "float32", (H,), SCRATCHPAD), Arg("cnt", IN, "int32", (B,), SCRATCHPAD),
          Arg("seq", IN, "int32", (2,), SCRATCHPAD), Arg("o", OUT, "bfloat16", (B, H, D), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=2.0 ** -6, expect="pass")
