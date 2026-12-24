import triton
import triton.language as tl
@triton.jit
def _rpa_decode_kernel(q_ptr, k_ptr, v_ptr, c_ptr, lens_ptr, pages_ptr, o_ptr, HKV: tl.constexpr,
                       G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
                       PPS: tl.constexpr, BKV: tl.constexpr, SCALE: tl.constexpr,
                       HAS_V_SCALE: tl.constexpr, V_SCALE: tl.constexpr, AHEAD: tl.constexpr):
    """Sequence pid, block by block as v3 runs a decode, two KV heads at a time: every head's query and new token
    read first, each pair's K and V read AHEAD + 1 pairs before it is computed (lens and pages prefetched); then
    the new K and V stored at token kv_len - 1. The score scaled by SCALE and p @ V by V_SCALE."""
    b = tl.program_id(0)
    rd = tl.arange(0, D)
    rg = tl.arange(0, GP)
    rows = rg[:, None] < G
    NP: tl.constexpr = HKV // 2
    NI: tl.constexpr = PPS * PS // BKV * NP
    qs, kns, vns = (), (), ()
    for h in tl.static_range(HKV):
        q, kn, vn = _rpa_new_token(q_ptr, k_ptr, v_ptr, b, h, HKV, G, GP, D)
        qs, kns, vns = qs + (q,), kns + (kn,), vns + (vn,)
    ahead = ()
    for k in tl.static_range(AHEAD + 1):
        if k < NI:
            ahead = ahead + (_rpa_pair_kv(c_ptr, pages_ptr, b, k, HKV, D, PS, PPS, BKV),)
    pos = tl.load(lens_ptr + b) - 1
    slot = tl.load(pages_ptr + b * PPS + pos // PS) * PS + pos % PS
    ls, accs = (), ()
    for h in tl.static_range(HKV):
        l, acc = _rpa_start(vns[h], GP, D, HAS_V_SCALE, V_SCALE)
        ls, accs = ls + (l,), accs + (acc,)
    ms = ls
    for i in tl.static_range(NI // NP):
        live = i * BKV + tl.arange(0, BKV) < pos
        for hp in tl.static_range(NP):
            if i * NP + hp + AHEAD + 1 < NI:
                ahead = ahead + (_rpa_pair_kv(c_ptr, pages_ptr, b, i * NP + hp + AHEAD + 1, HKV, D, PS, PPS, BKV),)
            kva, kvb = ahead[0]
            ahead = _rest(ahead)
            kba, vba = tl.split(layout_constraint(tl.permute(kva, (0, 2, 1)), lane_layout(1, 3, (0, 2))))
            kbb, vbb = tl.split(layout_constraint(tl.permute(kvb, (0, 2, 1)), lane_layout(1, 3, (0, 2))))
            sa = _rpa_scores(qs[2 * hp], kba, live, SCALE)
            sb = _rpa_scores(qs[2 * hp + 1], kbb, live, SCALE)
            if i == 0:
                ma = _rpa_new_score(qs[2 * hp], kns[2 * hp], SCALE)
                mb = _rpa_new_score(qs[2 * hp + 1], kns[2 * hp + 1], SCALE)
            else:
                ma, mb = ms[2 * hp], ms[2 * hp + 1]
            na = tl.maximum(ma, tl.max(sa, axis=1))
            nb = tl.maximum(mb, tl.max(sb, axis=1))
            aa, ab = tl.exp(ma - na), tl.exp(mb - nb)
            pa, pb = tl.exp(sa - na[:, None]), tl.exp(sb - nb[:, None])
            ls = _put2(ls, 2 * hp, ls[2 * hp] * aa + tl.sum(pa, axis=1), ls[2 * hp + 1] * ab + tl.sum(pb, axis=1))
            ms = _put2(ms, 2 * hp, na, nb)
            acca = _rpa_pv(pa, tl.where(live[:, None], vba, 0.0), accs[2 * hp], aa, HAS_V_SCALE, V_SCALE)
            accb = _rpa_pv(pb, tl.where(live[:, None], vbb, 0.0), accs[2 * hp + 1], ab, HAS_V_SCALE, V_SCALE)
            accs = _put2(accs, 2 * hp, acca, accb)
    for h in tl.static_range(HKV):
        tl.store(o_ptr + ((b * HKV + h) * G + rg[:, None]) * D + rd[None, :],
                 (accs[h] / ls[h][:, None]).to(o_ptr.dtype.element_ty), mask=rows)
    row = c_ptr + slot * (2 * HKV * D) + rd
    for h in tl.static_range(HKV):
        tl.store(row + (2 * h) * D, kns[h])
        tl.store(row + (2 * h + 1) * D, vns[h])

@triton.jit
def _rpa_new_token(q_ptr, k_ptr, v_ptr, b, h, HKV: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
                   D: tl.constexpr):
    """KV head h of sequence b: its query rows (GP, past G zero) and its new token's key and value in the cache's
    type."""
    rd = tl.arange(0, D)
    rg = tl.arange(0, GP)
    q = tl.load(q_ptr + ((b * HKV + h) * G + rg[:, None]) * D + rd[None, :], mask=rg[:, None] < G, other=0.0)
    kn = tl.load(k_ptr + (b * HKV + h) * D + rd)
    vn = tl.load(v_ptr + (b * HKV + h) * D + rd)
    return q, kn, vn

@triton.jit
def _rpa_pair_kv(c_ptr, pages_ptr, b, it: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
                 PPS: tl.constexpr, BKV: tl.constexpr):
    """Item `it` of a sequence's blocks times head pairs: the K and V rows of its two heads in its block."""
    pg = _rpa_pages(pages_ptr, b, (it // (HKV // 2)) * BKV, PPS, PS, BKV)
    h: tl.constexpr = 2 * (it % (HKV // 2))
    return _rpa_block_kv(c_ptr, pg, h, HKV, D, PS, BKV), _rpa_block_kv(c_ptr, pg, h + 1, HKV, D, PS, BKV)

@triton.jit
def _rpa_pages(pages_ptr, b, start, PPS: tl.constexpr, PS: tl.constexpr, BKV: tl.constexpr):
    """The page table's entries of sequence b's block of BKV tokens from token `start`."""
    return tl.load(pages_ptr + b * PPS + start // PS + tl.arange(0, BKV // PS))

@triton.jit
def _rpa_block_kv(c_ptr, pg, h, HKV: tl.constexpr, D: tl.constexpr, PS: tl.constexpr, BKV: tl.constexpr):
    """KV head h's K and V rows of the block whose pages are `pg`, one DMA a token row, (BKV, 2, D)."""
    base = (pg[:, None, None] * PS + tl.arange(0, PS)[None, :, None]) * (2 * HKV * D)
    return tl.reshape(tl.load(c_ptr + (base + (2 * h) * D + tl.arange(0, 2 * D)[None, None, :])), (BKV, 2, D))

@triton.jit
def _rpa_start(vn, GP: tl.constexpr, D: tl.constexpr, HAS_V_SCALE: tl.constexpr, V_SCALE: tl.constexpr):
    """A head before its first block, over its new token alone: (running sum, accumulator)."""
    acc = tl.zeros((GP, D), dtype=tl.float32) + vn.to(tl.float32)[None, :]
    if HAS_V_SCALE:
        acc = acc * V_SCALE
    return tl.full((GP,), 1.0, dtype=tl.float32), acc

@triton.jit
def _rest(t):
    """The tuple `t` without its first entry."""
    out = ()
    for i in tl.static_range(1, len(t)):
        out = out + (t[i],)
    return out
from triton.language.extra.pytorchsim import layout_constraint as layout_constraint

@triton.constexpr_function
def lane_layout(axis, rank=2, inner=None):
    """The machine's lanes along `axis`, one element each; the lane count is the target's. `inner` orders the other
    dims inside a lane, the fastest first (default: the last first), so a dim given last is each lane's outermost."""
    from pytorchsim_triton_compiler.contract import machine
    from triton.experimental.gluon.language._layouts import BlockedLayout
    axis = getattr(axis, "value", axis)
    rank = getattr(rank, "value", rank)
    inner = getattr(inner, "value", inner)
    tpw = [1] * rank
    tpw[axis] = machine.VECTORLANE_SIZE
    rest = [d for d in reversed(range(rank)) if d != axis] if inner is None else [int(d) for d in inner]
    if sorted(rest + [axis]) != list(range(rank)):
        raise ValueError(f"lane_layout: inner {rest} with lane axis {axis} is no order of {rank} dims")
    order = [axis] + rest
    return BlockedLayout(size_per_thread=[1] * rank, threads_per_warp=tpw,
                         warps_per_cta=[1] * rank, order=order)

@triton.jit
def _rpa_scores(q, kb, live, SCALE: tl.constexpr):
    """One block's scores q @ K^T of a head, scaled and masked to its live tokens."""
    s = tl.dot(q, tl.trans(kb.to(tl.bfloat16)), out_dtype=tl.float32) * SCALE
    return tl.where(live[None, :], s, -1.0e30)

@triton.jit
def _rpa_new_score(q, kn, SCALE: tl.constexpr):
    """A head's score of its new token, the running max before its first block."""
    return tl.sum(q.to(tl.float32) * kn.to(tl.float32)[None, :], axis=1) * SCALE

@triton.jit
def _put2(t, at: tl.constexpr, x, y):
    """The tuple `t` with x in place of its entry at `at` and y in place of the next."""
    out = ()
    for i in tl.static_range(len(t)):
        if i == at:
            out = out + (x,)
        elif i == at + 1:
            out = out + (y,)
        else:
            out = out + (t[i],)
    return out

@triton.jit
def _rpa_pv(p, vb, acc, alpha, HAS_V_SCALE: tl.constexpr, V_SCALE: tl.constexpr):
    """The accumulator rescaled by alpha plus one block's p @ V, scaled by V_SCALE."""
    pv = tl.dot(p.to(tl.bfloat16), vb.to(tl.bfloat16), out_dtype=tl.float32)
    if HAS_V_SCALE:
        pv = pv * V_SCALE
    return acc * alpha[:, None] + pv
