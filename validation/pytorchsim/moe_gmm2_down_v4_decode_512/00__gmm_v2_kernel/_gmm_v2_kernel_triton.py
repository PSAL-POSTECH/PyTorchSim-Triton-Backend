import triton
import triton.language as tl


@triton.jit
def _fetch_meta(group_ptr, m_ptr, gm):
    """(expert, first row, end row) of step gm; the arrays go on for three steps past the last."""
    return tl.load(group_ptr + gm), tl.load(m_ptr + gm), tl.load(m_ptr + gm + 1)


@triton.jit
def _fetch_lhs(a_ptr, meta, more, K: tl.constexpr, QB: tl.constexpr, TM: tl.constexpr):
    """lhs_index_map: the step's rows from the 8-row block its first is in, K whole, 128 rows a tile; nothing is read
    unless `more`."""
    g, m_start, m_end = meta
    xs = ()
    for b in tl.static_range(TM // 128):
        rm, rk = m_start - m_start % 8 + b * 128 + tl.arange(0, 128), tl.arange(0, QB)
        read = ((rm < m_end) & more)[:, None]
        for k in tl.static_range(K // QB):
            xs = xs + (tl.load(a_ptr + rm[:, None] * K + (k * QB + rk)[None, :], mask=read, other=0.0),)
    return xs


@triton.jit
def _fetch_weight(w_ptr, meta, more, K: tl.constexpr, N: tl.constexpr, QB: tl.constexpr, BN: tl.constexpr, H: tl.constexpr):
    """rhs_weight_index_map: the expert's whole weight, gate and up; nothing unless `more`."""
    g, m_start, m_end = meta
    rk, rn = tl.arange(0, QB), tl.arange(0, BN)
    ws = ()
    for n in tl.static_range(N // BN):
        for h in tl.static_range(H):
            for k in tl.static_range(K // QB):
                col = h * N + n * BN + rn
                ws = ws + (tl.load(w_ptr + g.to(tl.int64) * (K * H * N) + (k * QB + rk)[:, None] * (H * N) + col[None, :], mask=more),)
    return ws


@triton.jit
def _fetch_scale(s_ptr, meta, more, K: tl.constexpr, N: tl.constexpr, QB: tl.constexpr, BN: tl.constexpr, H: tl.constexpr):
    """rhs_scale_index_map: the scales of the expert's weight, gate and up; nothing unless `more`."""
    g, m_start, m_end = meta
    ss = ()
    for n in tl.static_range(N // BN):
        for h in tl.static_range(H):
            for k in tl.static_range(K // QB):
                ss = ss + (tl.load(s_ptr + (g * (K // QB) + k) * (H * N) + h * N + n * BN + tl.arange(0, BN), mask=more),)
    return ss


@triton.jit
def _quantize_lhs_block(x):
    """_quantize_lhs_block: a block of rows as fp8 and each row's scale, in the rows' own bf16."""
    s = (tl.max(tl.abs(x), axis=1).to(tl.float32) / 448.0).to(tl.bfloat16)
    inv = tl.where(s == 0.0, 0.0, 1.0 / s.to(tl.float32)).to(tl.bfloat16)
    return (x * inv[:, None]).to(tl.float8e4nv), s.to(tl.float32)


@triton.jit
def _matmul(o_ptr, xs, ws, ss, meta, K: tl.constexpr, N: tl.constexpr, QB: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
            ACT: tl.constexpr):
    """_matmul of a bucket of BM rows: the columns BN at a time and, inside, the K blocks, each quantized where it is
    first used. The step's rows are stored when all of its columns are done; rows of other groups are not."""
    NK: tl.constexpr = K // QB
    H: tl.constexpr = 1 if ACT == 0 else 2
    MB: tl.constexpr = BM // 128
    g, m_start, m_end = meta
    rn = tl.arange(0, BN)
    qs, cs, outs = (), (), ()
    for n in tl.static_range(N // BN):
        ys = ()
        for h in tl.static_range(H):
            acc = ()
            for k in tl.static_range(NK):
                w, s = ws[(n * H + h) * NK + k], ss[(n * H + h) * NK + k]
                now = ()
                for b in tl.static_range(MB):
                    if n == 0 and h == 0:
                        q, c = _quantize_lhs_block(xs[b * NK + k])
                        qs, cs = qs + (q,), cs + (c,)
                    y = tl.dot(qs[k * MB + b], w, out_dtype=tl.float32) * s[None, :] * cs[k * MB + b][:, None]
                    if k > 0:
                        y = acc[b] + y
                    now = now + (y,)
                acc = now
            ys = ys + (acc,)
        for b in tl.static_range(MB):
            y = ys[0][b]
            if ACT != 0:
                up = ys[1][b]
                if ACT == 2:
                    y = tl.minimum(y, 10.0)
                    up = tl.maximum(tl.minimum(up, 10.0), -10.0)
                y = y / (1.0 + tl.exp(-y)) * up
            outs = outs + (y.to(tl.bfloat16),)
    for n in tl.static_range(N // BN):
        for b in tl.static_range(MB):
            rm = m_start - m_start % 8 + b * 128 + tl.arange(0, 128)
            own = ((rm >= m_start) & (rm < m_end))[:, None]
            tl.store(o_ptr + rm[:, None] * N + (n * BN + rn)[None, :], outs[n * MB + b], mask=own)


@triton.jit
def _gmm_v2_kernel(a_ptr, w_ptr, s_ptr, group_ptr, m_ptr, n_ptr, o_ptr, K: tl.constexpr, N: tl.constexpr, QB: tl.constexpr,
                   TM: tl.constexpr, BUCKETS: tl.constexpr, BN: tl.constexpr, ACT: tl.constexpr):
    """tokamax gmm_v2, its one program: emit_pipeline's loop over the gm steps (the n and k tiles are the whole of N and K).
    Step gm is rows [m_ptr[gm], m_ptr[gm + 1]) times the fp8 weight of expert group_ptr[gm]; there are n_ptr[0] steps.
    Rows and weights have three buffers, scales two: while step gm computes, the rows and the weight of step gm + 2 and the
    scales of step gm + 1 are read. A step computes the smallest bucket of 128 rows that covers its own (select_bucket_idx).
    BUCKETS: bit i set where a step of the launch needs 128 (i + 1) rows.
    ACT 0: the N columns; 1 (silu), 2 (silu_and_mul_with_clamp): 2 N columns, the first N the gate of the others."""
    H: tl.constexpr = 1 if ACT == 0 else 2
    NG = tl.load(n_ptr)
    m0, m1, m2 = _fetch_meta(group_ptr, m_ptr, 0), _fetch_meta(group_ptr, m_ptr, 1), _fetch_meta(group_ptr, m_ptr, 2)
    w0 = _fetch_weight(w_ptr, m0, True, K, N, QB, BN, H)
    s0 = _fetch_scale(s_ptr, m0, True, K, N, QB, BN, H)
    x0 = _fetch_lhs(a_ptr, m0, True, K, QB, TM)
    w1 = _fetch_weight(w_ptr, m1, 1 < NG, K, N, QB, BN, H)
    x1 = _fetch_lhs(a_ptr, m1, 1 < NG, K, QB, TM)
    for gm in range(0, NG):
        m3 = _fetch_meta(group_ptr, m_ptr, gm + 3)
        s1 = _fetch_scale(s_ptr, m1, gm + 1 < NG, K, N, QB, BN, H)
        w2 = _fetch_weight(w_ptr, m2, gm + 2 < NG, K, N, QB, BN, H)
        x2 = _fetch_lhs(a_ptr, m2, gm + 2 < NG, K, QB, TM)
        if BUCKETS == 1:
            _matmul(o_ptr, x0, w0, s0, m0, K, N, QB, 128, BN, ACT)
        if BUCKETS == 3:
            if m0[2] - (m0[1] - m0[1] % 8) <= 128:
                _matmul(o_ptr, x0, w0, s0, m0, K, N, QB, 128, BN, ACT)
            else:
                _matmul(o_ptr, x0, w0, s0, m0, K, N, QB, 256, BN, ACT)
        m0, m1, m2 = m1, m2, m3
        x0, w0, s0 = x1, w1, s1
        x1, w1 = x2, w2
