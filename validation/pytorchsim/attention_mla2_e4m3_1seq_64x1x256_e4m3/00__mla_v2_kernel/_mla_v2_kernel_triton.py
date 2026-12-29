import triton
import triton.language as tl


@triton.jit
def _put(t, at: tl.constexpr, x):
    """The tuple `t` with x in place of its entry at `at`."""
    out = ()
    for i in tl.static_range(len(t)):
        if i == at:
            out = out + (x,)
        else:
            out = out + (t[i],)
    return out


@triton.jit
def _fetch_bq(q_ptr, qr_ptr, q0s, qls, bq, H: tl.constexpr, D: tl.constexpr, R: tl.constexpr, BT: tl.constexpr,
              NS: tl.constexpr, BS: tl.constexpr):
    """_fetch_bq: the query block at token `bq` of every sequence of the batch, split by split; rows past the end are not read."""
    rm, rd, rr = tl.arange(0, BT * H), tl.arange(0, D), tl.arange(0, R)
    qs, rs = (), ()
    for u in tl.static_range(BS * NS):
        t = bq + (u % NS) * BT
        at = (q0s[u // NS] + t) * H + rm
        live = (rm < tl.minimum(tl.maximum(qls[u // NS] - t, 0), BT) * H)[:, None]
        qs = qs + (tl.load(q_ptr + at[:, None] * D + rd[None, :], mask=live),)
        rs = rs + (tl.load(qr_ptr + at[:, None] * R + rr[None, :], mask=live),)
    return qs, rs


@triton.jit
def _pages(pages_ptr, first, k, PPS: tl.constexpr, BP: tl.constexpr, BS: tl.constexpr):
    """The page numbers of KV block `k` of every sequence."""
    pgs = ()
    for u in tl.static_range(BS * BP):
        pgs = pgs + (tl.load(pages_ptr + (first + u // BP) * PPS + k * BP + u % BP),)
    return pgs


@triton.jit
def _fetch_bkv(kc_ptr, kr_ptr, c_ptr, pgs, q0s, olds, ns, k, more, D: tl.constexpr, R: tl.constexpr, PS: tl.constexpr,
               BP: tl.constexpr, BS: tl.constexpr, QL: tl.constexpr):
    """_fetch_bkv: the KV block `k` of every sequence, in pages `pgs`: its cached rows from the cache, and the step's own from
    kc, kr (one row a sequence where the step's query length QL is 1); nothing is read unless `more`. The rows no key fills keep
    what they held: the score mask gives them probability 0."""
    rd, rr, rp = tl.arange(0, D), tl.arange(0, R), tl.arange(0, PS)
    W: tl.constexpr = D + R
    kcs, krs, ncs, nrs = (), (), (), ()
    for u in tl.static_range(BS * BP):
        p0 = (k * BP + u % BP) * PS
        old, n = olds[u // BP], ns[u // BP]
        lo = tl.where(more, tl.minimum(tl.maximum(old - p0, 0), PS), 0)
        cached = (rp < lo)[:, None]
        row = c_ptr + pgs[u].to(tl.int64) * (PS * W) + rp[:, None] * W
        kcs = kcs + (tl.load(row + rd[None, :], mask=cached),)
        krs = krs + (tl.load(row + D + rr[None, :], mask=cached),)
        if QL != 1:
            hi = tl.where(more, tl.minimum(tl.maximum(n - p0, 0), PS), 0)
            new = ((rp >= lo) & (rp < hi))[:, None]
            t = q0s[u // BP] + p0 - old + rp
            ncs = ncs + (tl.load(kc_ptr + t[:, None] * D + rd[None, :], mask=new),)
            nrs = nrs + (tl.load(kr_ptr + t[:, None] * R + rr[None, :], mask=new),)
        elif u % BP == 0:
            here = more & (old >= p0) & (old < p0 + BP * PS)
            ncs = ncs + (tl.load(kc_ptr + q0s[u // BP] * D + rd, mask=here),)
            nrs = nrs + (tl.load(kr_ptr + q0s[u // BP] * R + rr, mask=here),)
    return kcs, krs, ncs, nrs


@triton.jit
def _pack_new_kv(raw, olds, k, PS: tl.constexpr, BP: tl.constexpr, BS: tl.constexpr, QL: tl.constexpr):
    """_pack_new_kv: the fetched KV block `k` with the step's own rows put in their places."""
    kc0, kr0, ncs, nrs = raw
    rp = tl.arange(0, PS)
    kcs, krs = (), ()
    for u in tl.static_range(BS * BP):
        at = olds[u // BP] - (k * BP + u % BP) * PS
        if QL != 1:
            cached = (rp < at)[:, None]
            kcs = kcs + (tl.where(cached, kc0[u], ncs[u]),)
            krs = krs + (tl.where(cached, kr0[u], nrs[u]),)
        else:
            own = (rp == at)[:, None]
            kcs = kcs + (tl.where(own, ncs[u // BP][None, :], kc0[u]),)
            krs = krs + (tl.where(own, nrs[u // BP][None, :], kr0[u]),)
    return kcs, krs


@triton.jit
def _write_bkv(c_ptr, pgs, kcs, krs, olds, ns, k, now, D: tl.constexpr, R: tl.constexpr, PS: tl.constexpr,
               BP: tl.constexpr, BS: tl.constexpr):
    """start_update_kv_cache: the block's rows that are the step's own, stored into the cache if `now`."""
    rd, rr, rp = tl.arange(0, D), tl.arange(0, R), tl.arange(0, PS)
    W: tl.constexpr = D + R
    for u in tl.static_range(BS * BP):
        at = (k * BP + u % BP) * PS + rp
        own = ((at >= olds[u // BP]) & (at < ns[u // BP]) & now)[:, None]
        row = c_ptr + pgs[u].to(tl.int64) * (PS * W) + rp[:, None] * W
        tl.store(row + rd[None, :], kcs[u], mask=own)
        tl.store(row + D + rr[None, :], krs[u], mask=own)


@triton.jit
def _step1(q, r, kcs, krs, b: tl.constexpr, last, kb, m0, l0, PS: tl.constexpr, BP: tl.constexpr, SM: tl.constexpr):
    """flash_attention_step1_qk_softmax: (p of every page, decay, max, sum)."""
    rp = tl.arange(0, PS)
    m, ss, ps = m0, (), ()
    for j in tl.static_range(BP):
        s = tl.dot(q, tl.trans(kcs[b * BP + j]), out_dtype=tl.float32) + tl.dot(r, tl.trans(krs[b * BP + j]), out_dtype=tl.float32)
        s = tl.where(kb + j * PS + rp[None, :] <= last[:, None], (s * SM).to(tl.bfloat16).to(tl.float32), -3.0e38)
        m = tl.maximum(m, tl.max(s, axis=1))
        ss = ss + (s,)
    e = tl.exp(m0 - m)
    l = e * l0
    for j in tl.static_range(BP):
        p = tl.exp(ss[j] - m[:, None])
        l += tl.sum(p, axis=1)
        ps = ps + (p.to(tl.float8e4nv),)
    return ps, e, m, l


@triton.jit
def _step2(ps, kcs, b: tl.constexpr, e, acc, BP: tl.constexpr):
    """flash_attention_step2_pv."""
    a = e[:, None] * acc
    for j in tl.static_range(BP):
        a += tl.dot(ps[j], kcs[b * BP + j], out_dtype=tl.float32)
    return a


@triton.jit
def _mla_v2_kernel(q_ptr, qr_ptr, kc_ptr, kr_ptr, c_ptr, cu_ptr, lens_ptr, pages_ptr, o_ptr, H: tl.constexpr, D: tl.constexpr,
                   R: tl.constexpr, PS: tl.constexpr, PPS: tl.constexpr, BP: tl.constexpr, BT: tl.constexpr,
                   NS: tl.constexpr, SM: tl.constexpr, BS: tl.constexpr, QL: tl.constexpr):
    """tpu-inference mla_ragged_paged_attention with its loops, blocks and order (mla/v2/kernel.py): sequences
    [pid * BS, pid * BS + BS); a query block is NS splits of BT tokens, a KV block BP pages of PS rows. Both are read one
    block ahead, and a split's p @ V is issued beside the next split's q @ K."""
    first = tl.program_id(0) * BS
    BQ: tl.constexpr = BT * NS
    M: tl.constexpr = BT * H
    U: tl.constexpr = BS * NS
    rm, rd = tl.arange(0, M), tl.arange(0, D)
    q0s, qls, ns, olds = (), (), (), ()
    for b in tl.static_range(BS):
        q0 = tl.load(cu_ptr + first + b)
        ql = tl.load(cu_ptr + first + b + 1) - q0
        n = tl.load(lens_ptr + first + b)
        q0s, qls, ns, olds = q0s + (q0,), qls + (ql,), ns + (n,), olds + (n - ql,)
    n_max, q_max = ns[0], qls[0]
    for b in tl.static_range(1, BS):
        n_max, q_max = tl.maximum(n_max, ns[b]), tl.maximum(q_max, qls[b])
    NK = (n_max + BP * PS - 1) // (BP * PS)
    qs, rs = _fetch_bq(q_ptr, qr_ptr, q0s, qls, 0, H, D, R, BT, NS, BS)
    pg0 = _pages(pages_ptr, first, 0, PPS, BP, BS)
    pgs = pg0
    raw = _fetch_bkv(kc_ptr, kr_ptr, c_ptr, pgs, q0s, olds, ns, 0, True, D, R, PS, BP, BS, QL)
    for bq in range(0, q_max, BQ):
        qs2, rs2 = _fetch_bq(q_ptr, qr_ptr, q0s, qls, bq + BQ, H, D, R, BT, NS, BS)
        ms, ls, accs = (), (), ()
        for u in tl.static_range(U):
            ms = ms + (tl.full((M,), float("-inf"), tl.float32),)
            ls = ls + (tl.zeros((M,), dtype=tl.float32),)
            accs = accs + (tl.zeros((M, D), dtype=tl.float32),)
        for k in range(0, NK):
            # get_next_bkv_ids: the next block of this query block, or the first block again for the next one
            k2 = tl.where(k + 1 < NK, k + 1, 0)
            more = (k + 1 < NK) | (bq + BQ < q_max)
            pg = _pages(pages_ptr, first, k + 1, PPS, BP, BS)
            pgs2 = ()
            for u in tl.static_range(BS * BP):
                pgs2 = pgs2 + (tl.where(k + 1 < NK, pg[u], pg0[u]),)
            raw2 = _fetch_bkv(kc_ptr, kr_ptr, c_ptr, pgs2, q0s, olds, ns, k2, more, D, R, PS, BP, BS, QL)
            kcs, krs = _pack_new_kv(raw, olds, k, PS, BP, BS, QL)
            _write_bkv(c_ptr, pgs, kcs, krs, olds, ns, k, bq == 0, D, R, PS, BP, BS)
            kb = k * (BP * PS)
            ps, e, m, l = _step1(qs[0], rs[0], kcs, krs, 0, olds[0] + bq + rm // H, kb, ms[0], ls[0], PS, BP, SM)
            ms, ls = _put(ms, 0, m), _put(ls, 0, l)
            for u in tl.static_range(1, U):
                last = olds[u // NS] + bq + (u % NS) * BT + rm // H
                ps2, e2, m, l = _step1(qs[u], rs[u], kcs, krs, u // NS, last, kb, ms[u], ls[u], PS, BP, SM)
                accs = _put(accs, u - 1, _step2(ps, kcs, (u - 1) // NS, e, accs[u - 1], BP))
                ms, ls = _put(ms, u, m), _put(ls, u, l)
                ps, e = ps2, e2
            accs = _put(accs, U - 1, _step2(ps, kcs, BS - 1, e, accs[U - 1], BP))
            pgs, raw = pgs2, raw2
        for u in tl.static_range(U):
            t = bq + (u % NS) * BT
            at = (q0s[u // NS] + t) * H + rm
            tl.store(o_ptr + at[:, None] * D + rd[None, :], (accs[u] / ls[u][:, None]).to(tl.float8e4nv))
        qs, rs = qs2, rs2
