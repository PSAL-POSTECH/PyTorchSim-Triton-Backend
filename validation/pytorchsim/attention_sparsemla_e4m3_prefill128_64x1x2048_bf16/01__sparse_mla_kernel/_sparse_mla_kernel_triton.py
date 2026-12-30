import triton
import triton.language as tl
from triton.language.extra import pytorchsim


@triton.jit
def _sparse_mla_kernel(q_ptr, acc_ptr, l_ptr, m_ptr, nope_ptr, rope_ptr, sink_ptr, cnt_ptr, seq_ptr, o_ptr, H: tl.constexpr,
                       HL: tl.constexpr, D: tl.constexpr, DN: tl.constexpr, NW: tl.constexpr, RW: tl.constexpr, K: tl.constexpr,
                       SM: tl.constexpr, B: tl.constexpr, LB: tl.constexpr):
    """tpu-inference sparse_mla.py _attention_kernel, one program: the B = 2 ** LB query tokens from seq[0] + program_id * B on,
    each its own sequence of the K entries gathered for it, cnt[t] of them real. cnt and seq (the call's first token and its
    last's next) are kv_lens_ref and start_end_seq_idx_ref, scalar prefetches there; the gathered entries are those of the
    call alone, from its first token on. Each argument's batch is one tile, fetched before the first token; then token b's
    scores come before the output of token b - 1. A row of rope is RW columns, all of them fetched, turned over the lanes so
    that its first D - DN follow the DN of nope."""
    r0 = tl.program_id(0) * B
    t0 = tl.load(seq_ptr) + r0
    rb = tl.arange(0, B)
    rh = tl.arange(0, H)
    rd = tl.arange(0, D)
    rk = tl.arange(0, K)
    r8 = tl.arange(0, 8)
    rw = tl.arange(0, RW)
    # fetch_bq_batch, fetch_swa_batch, fetch_bkv_batch
    row = ((r0 + rb).to(tl.int64)[:, None] * K + rk[None, :])[:, :, None]
    head = ((t0 + rb)[:, None] * H + rh[None, :])[:, :, None]
    batch = (tl.load(nope_ptr + row * NW + rd[None, None, :]),
             tl.load(nope_ptr + row * NW + DN + r8[None, None, :]),
             tl.load(rope_ptr + row * RW + ((rw + RW - DN % RW) % RW)[None, None, :]),
             tl.load(q_ptr + head * D + rd[None, None, :]),
             tl.load(acc_ptr + head * D + rd[None, None, :]))
    # each cut into its tokens' tiles: the columns over the lanes as the arguments have them, a lane's rows one column after
    # another and the token outermost, so that a cut moves nothing
    of = ()
    for x in tl.static_range(5):
        cut = (batch[x],)
        for s in tl.static_range(LB):
            halves = ()
            for i in tl.static_range(1 << s):
                if s + 1 < LB:
                    if x == 1 or x == 2:
                        y = tl.permute(tl.reshape(cut[i], (2, B >> (s + 1), K, batch[x].shape[2])), (1, 2, 3, 0))
                        a, z = tl.split(pytorchsim.layout_constraint(y, pytorchsim.lane_layout((2, 1, 0, 3))))
                    else:
                        y = tl.permute(tl.reshape(cut[i], (2, B >> (s + 1), batch[x].shape[1], D // 128, 128)), (1, 2, 3, 4, 0))
                        a, z = tl.split(pytorchsim.layout_constraint(y, pytorchsim.lane_layout((3, 1, 2, 0, 4))))
                else:
                    if x == 1 or x == 2:
                        y = tl.permute(tl.reshape(cut[i], (2, K, batch[x].shape[2])), (1, 2, 0))
                        a, z = tl.split(pytorchsim.layout_constraint(y, pytorchsim.lane_layout((1, 0, 2))))
                    else:
                        y = tl.permute(tl.reshape(cut[i], (2, batch[x].shape[1], D // 128, 128)), (1, 2, 3, 0))
                        a, z = tl.split(pytorchsim.layout_constraint(y, pytorchsim.lane_layout((2, 0, 1, 3))))
                halves = halves + (a, z)
            cut = halves
        tiles = ()
        for i in tl.static_range(B):
            tiles = tiles + (tl.reshape(cut[i], (batch[x].shape[1], batch[x].shape[2])),)
        of = of + (tiles,)
    codes, e8s, ropes, qs, accs = of
    sinks = tl.load(sink_ptr + rh)
    expand = (r8[:, None] == (rd // 64)[None, :]).to(tl.bfloat16)   # _make_dsv4_fp8_scale_expand_matrix
    ps, kvs, es, lo, outs = (), (), (), (), ()
    for b in tl.static_range(B):
        t = t0 + b
        n = tl.load(cnt_ptr + t)
        kv = _load_bkv(codes[b], e8s[b], ropes[b], expand, n, rd, rk, DN)
        q = qs[b]
        if b > 1:
            q = tl.where(outs[b - 2] == float("inf"), outs[b - 2], q)
        p, e, l = _step1_qk_softmax(q, kv, n, tl.load(m_ptr + t * HL + rh), tl.load(l_ptr + t * HL + rh), sinks, rk, SM)
        if b > 0:
            out = _step2_pv(ps[b - 1], kvs[b - 1], es[b - 1], accs[b - 1], lo[b - 1])
            tl.store(o_ptr + ((t - 1) * H + rh)[:, None] * D + rd[None, :], out)
            outs = outs + (out,)
        ps, kvs, es, lo = ps + (p,), kvs + (kv,), es + (e,), lo + (l,)
    out = _step2_pv(ps[B - 1], kvs[B - 1], es[B - 1], accs[B - 1], lo[B - 1])
    tl.store(o_ptr + ((t0 + B - 1) * H + rh)[:, None] * D + rd[None, :], out)


@triton.jit
def _load_bkv(code, e8, rope, expand, n, rd, rk, DN: tl.constexpr):
    # _dequant_dsv4_fp8: fp8 e4m3 codes and an e8m0 scale for every 64 of them. Triton has no e8m0 type, so its convert to
    # f32 is written out: the code is the exponent, 0 is 2 ** -127 and 255 a NaN
    nope = code.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
    e = e8.to(tl.int32)
    scales = tl.where(e == 255, 0x7FC00000, tl.where(e == 0, 0x00400000, e << 23)).to(tl.float32, bitcast=True).to(tl.bfloat16)
    scales = tl.dot(scales, expand, out_dtype=tl.float32).to(tl.bfloat16)
    nope = nope * scales
    rope = tl.broadcast_to(rope[:, None, :], (rk.shape[0], rd.shape[0] // rope.shape[1], rope.shape[1]))
    rope = tl.reshape(rope, (rk.shape[0], rd.shape[0]))     # column d has rope's d - DN, around
    kv = tl.where((rd < DN)[None, :], nope, rope)
    return tl.where((rk < n)[:, None], kv, 0.0)


@triton.jit
def _step1_qk_softmax(q, kv, n, m_prev, l_prev, sinks, rk, SM: tl.constexpr):
    s = tl.dot(q, tl.trans(kv), out_dtype=tl.float32) * SM
    s = tl.where((rk < n)[None, :], s, -3.4028234663852886e38)
    m = tl.maximum(m_prev, tl.max(s, axis=1))
    p = tl.exp(s - m[:, None])
    e = tl.exp(m_prev - m)
    l = e * l_prev + tl.sum(p, axis=1) + tl.exp(sinks - m)
    return p, e, l


@triton.jit
def _step2_pv(p, kv, e, acc_prev, l):
    acc = e[:, None] * acc_prev.to(tl.float32) + tl.dot(p.to(tl.bfloat16), kv, out_dtype=tl.float32)   # tl.dot takes one type
    return (acc * (1.0 / l)[:, None]).to(tl.bfloat16)
