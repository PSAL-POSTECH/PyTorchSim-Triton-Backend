import triton
import triton.language as tl
from triton.language.extra.pytorchsim import lane_layout, layout_constraint


@triton.jit
def _rpa_queries(q_ptr, first, HKV: tl.constexpr, T: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                 BQC: tl.constexpr, NC: tl.constexpr):
    """The query rows of the block at token `first`, piece by piece and head by head."""
    r, rd = tl.arange(0, BQC * G), tl.arange(0, D)
    qs = ()
    for c in tl.static_range(NC):
        for h in tl.static_range(HKV):
            at = (h * T + first + c * BQC) * G + r
            qs = qs + (tl.load(q_ptr + at[:, None] * D + rd[None, :]),)
    return qs


@triton.jit
def _rpa_empty(HKV: tl.constexpr, G: tl.constexpr, D: tl.constexpr, BQC: tl.constexpr, NC: tl.constexpr,
               LANES: tl.constexpr):
    """A query block's state before its first KV block: (max, sum, accumulator) tuples. A row's max, sum and decay are
    LANES equal bf16 copies, as v3 keeps them."""
    ms, ls, accs = (), (), ()
    for i in tl.static_range(NC * HKV):
        ms = ms + (tl.full((BQC * G, LANES), -1.0e30, dtype=tl.bfloat16),)
        ls = ls + (tl.zeros((BQC * G, LANES), dtype=tl.bfloat16),)
        accs = accs + (tl.zeros((BQC * G, D), dtype=tl.bfloat16),)
    return ms, ls, accs


@triton.jit
def _rpa_kv_block(kv_ptr, base, start, HKV: tl.constexpr, D: tl.constexpr, BKVC: tl.constexpr):
    """The KV block at token `start`: every head's (BKVC, D, 2) of K and V."""
    r2 = tl.arange(0, 2 * D)
    kvs = ()
    for h in tl.static_range(HKV):
        at = (base + start + tl.arange(0, BKVC))[:, None] * (2 * HKV) + 2 * h
        kvs = kvs + (tl.permute(tl.reshape(tl.load(kv_ptr + at * D + r2[None, :]), (BKVC, 2, D)), (0, 2, 1)),)
    return kvs


@triton.jit
def _rpa_write_block(c_ptr, pg, ks, vs, HKV: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
                     BKVC: tl.constexpr):
    """A KV block stored into its pages `pg`."""
    rd = tl.arange(0, D)
    slot = tl.reshape(pg[:, None] * PS + tl.arange(0, PS)[None, :], (BKVC,)) * (2 * HKV * D)
    for h in tl.static_range(HKV):
        tl.store(c_ptr + (slot[:, None] + (2 * h) * D + rd[None, :]), ks[h])
        tl.store(c_ptr + (slot[:, None] + (2 * h + 1) * D + rd[None, :]), vs[h])


@triton.jit
def _rpa_broadcast_minor(x, K: tl.constexpr):
    """v3's broadcast_minor: a row's equal copies in x as K columns, the first K of them or all of them repeated."""
    R: tl.constexpr = x.shape[0]
    W: tl.constexpr = x.shape[1]
    if K < W:
        x, _ = tl.split(tl.permute(tl.reshape(x, (R, 2, W // 2)), (0, 2, 1)))
        x = _rpa_broadcast_minor(x, K)
    elif K > W:
        x = tl.reshape(tl.broadcast_to(x[:, None, :], (R, K // W, W)), (R, K))
    return x


@triton.jit
def _rpa_accumulate(x, a, new):
    """v3's update of a sum over the KV blocks, in bf16: decay * x + new."""
    return (_rpa_broadcast_minor(a, x.shape[1]).to(tl.float32) * x.to(tl.float32) + new).to(tl.bfloat16)


@triton.jit
def _rpa_softmax(s, live, m, l, SCALE: tl.constexpr):
    """v3's step 1 after the scores: (p, max, sum, decay), all in bf16."""
    s = tl.where(live, s * SCALE, -1.0e30)
    m_new = tl.maximum(m, tl.max(s, axis=1, keep_dims=True)).to(tl.bfloat16)
    p = tl.exp(s - _rpa_broadcast_minor(m_new, s.shape[1]).to(tl.float32))
    a = tl.exp(m.to(tl.float32) - m_new.to(tl.float32)).to(tl.bfloat16)
    l = _rpa_accumulate(l, a, tl.sum(p, axis=1, keep_dims=True))
    return p.to(tl.bfloat16), m_new, l, a


@triton.jit
def _rpa_put1(t, at: tl.constexpr, x):
    """The tuple `t` with x in place of its entry at `at`."""
    out = ()
    for i in tl.static_range(len(t)):
        if i == at:
            out = out + (x,)
        else:
            out = out + (t[i],)
    return out


@triton.jit
def _rpa_attend(qs, ks, ws, ms, ls, accs, first, start, n, HKV: tl.constexpr, G: tl.constexpr,
                BQC: tl.constexpr, NC: tl.constexpr, BKVC: tl.constexpr, SCALE: tl.constexpr):
    """v3's attention_loop: each head's scores, with the p @ V of the head before it issued beside them."""
    key = start + tl.arange(0, BKVC)
    kts, vs = (), ()
    for h in tl.static_range(HKV):
        kts = kts + (tl.trans(ks[h]),)
        vs = vs + (tl.where(key[:, None] < n, ws[h], 0.0),)
    lives = ()
    for c in tl.static_range(NC):
        row = first + c * BQC + tl.arange(0, BQC * G) // G
        lives = lives + ((row[:, None] >= key[None, :]) & (key[None, :] < n),)
    s = tl.dot(qs[0], kts[0], out_dtype=tl.float32)
    p, m, l, a = _rpa_softmax(s, lives[0], ms[0], ls[0], SCALE)
    ms, ls = _rpa_put1(ms, 0, m), _rpa_put1(ls, 0, l)
    for i in tl.static_range(1, NC * HKV):
        s = tl.dot(qs[i], kts[i % HKV], out_dtype=tl.float32)
        pv = tl.dot(p, vs[(i - 1) % HKV], out_dtype=tl.float32)
        p, m, l, a2 = _rpa_softmax(s, lives[i // HKV], ms[i], ls[i], SCALE)
        accs = _rpa_put1(accs, i - 1, _rpa_accumulate(accs[i - 1], a, pv))
        ms, ls = _rpa_put1(ms, i, m), _rpa_put1(ls, i, l)
        a = a2
    I: tl.constexpr = NC * HKV - 1
    pv = tl.dot(p, vs[HKV - 1], out_dtype=tl.float32)
    accs = _rpa_put1(accs, I, _rpa_accumulate(accs[I], a, pv))
    return ms, ls, accs


@triton.jit
def _rpa_put_block(o_ptr, first, ls, accs, HKV: tl.constexpr, T: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                   BQC: tl.constexpr, NC: tl.constexpr):
    """The query block's output, accumulator over sum, stored at token `first`."""
    r, rd = tl.arange(0, BQC * G), tl.arange(0, D)
    for c in tl.static_range(NC):
        for h in tl.static_range(HKV):
            at = (h * T + first + c * BQC) * G + r
            acc, l = accs[c * HKV + h].to(tl.float32), _rpa_broadcast_minor(ls[c * HKV + h], D).to(tl.float32)
            tl.store(o_ptr + at[:, None] * D + rd[None, :], (acc / l).to(o_ptr.dtype.element_ty))


@triton.jit
def _rpa_prefill_kernel(q_ptr, kv_ptr, c_ptr, lens_ptr, pages_ptr, o_ptr, HKV: tl.constexpr, T: tl.constexpr,
                        G: tl.constexpr, D: tl.constexpr, L: tl.constexpr, PS: tl.constexpr, PPS: tl.constexpr,
                        BQ: tl.constexpr, BQC: tl.constexpr, BKVC: tl.constexpr, LANES: tl.constexpr,
                        SCALE: tl.constexpr):
    """Sequence pid's prompt of L tokens, its first kv_len live: v3's query blocks in order, each over the KV blocks up
    to it and both read one block ahead; the last one writes the prompt's K and V into the cache."""
    b = tl.program_id(0)
    n = tl.load(lens_ptr + b)
    NC: tl.constexpr = BQ // BQC
    LAST: tl.constexpr = L - BQ
    qs = _rpa_queries(q_ptr, b * L, HKV, T, G, D, BQC, NC)
    kv0, ks, ws = _rpa_kv_block(kv_ptr, b * L, 0, HKV, D, BKVC), (), ()
    for h in tl.static_range(HKV):
        k0, w0 = tl.split(layout_constraint(kv0[h], lane_layout((1, 0, 2))))
        ks, ws = ks + (k0,), ws + (w0,)
    for first in range(0, LAST, BQ):
        ms, ls, accs = _rpa_empty(HKV, G, D, BQC, NC, LANES)
        q_next = _rpa_queries(q_ptr, b * L + first + BQ, HKV, T, G, D, BQC, NC)
        for start in range(0, first + BQ, BKVC):
            after = tl.where(start + BKVC < first + BQ, start + BKVC, 0)
            kvs, k_next, w_next = _rpa_kv_block(kv_ptr, b * L, after, HKV, D, BKVC), (), ()
            for h in tl.static_range(HKV):
                kb, wb = tl.split(layout_constraint(kvs[h], lane_layout((1, 0, 2))))
                k_next, w_next = k_next + (kb,), w_next + (wb,)
            ms, ls, accs = _rpa_attend(qs, ks, ws, ms, ls, accs, first, start, n, HKV, G, BQC, NC, BKVC, SCALE)
            ks, ws = k_next, w_next
        _rpa_put_block(o_ptr, b * L + first, ls, accs, HKV, T, G, D, BQC, NC)
        qs = q_next
    ml, ll, accl = _rpa_empty(HKV, G, D, BQC, NC, LANES)
    for start in range(0, L, BKVC):
        pg = tl.load(pages_ptr + b * PPS + start // PS + tl.arange(0, BKVC // PS))
        after = tl.where(start + BKVC < L, start + BKVC, 0)
        kvs, k_next, w_next = _rpa_kv_block(kv_ptr, b * L, after, HKV, D, BKVC), (), ()
        for h in tl.static_range(HKV):
            kb, wb = tl.split(layout_constraint(kvs[h], lane_layout((1, 0, 2))))
            k_next, w_next = k_next + (kb,), w_next + (wb,)
        _rpa_write_block(c_ptr, pg, ks, ws, HKV, D, PS, BKVC)
        ml, ll, accl = _rpa_attend(qs, ks, ws, ml, ll, accl, LAST, start, n, HKV, G, BQC, NC, BKVC, SCALE)
        ks, ws = k_next, w_next
    _rpa_put_block(o_ptr, b * L + LAST, ll, accl, HKV, T, G, D, BQC, NC)
