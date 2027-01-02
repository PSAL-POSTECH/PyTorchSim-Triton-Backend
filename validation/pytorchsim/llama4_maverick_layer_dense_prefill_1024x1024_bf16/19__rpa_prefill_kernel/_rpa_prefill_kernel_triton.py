

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['HKV', 'T', 'G', 'GP', 'D', 'L', 'PS', 'PPS', 'BQ', 'BQC', 'BKVC', 'LANES', 'SCALE'], 'kernel_name': '_rpa_prefill_kernel_0', 'backend_hash': '183D1C3B2EC6C3B2FD121D97320D030AE2187FC807AD0F71B3607C29C9229779', 'assert_indirect_indexing': False, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'q_ptr': '*bf16', 'kv_ptr': '*bf16', 'c_ptr': '*bf16', 'lens_ptr': '*i32', 'pages_ptr': '*i32', 'o_ptr': '*bf16', 'HKV': 'constexpr', 'T': 'constexpr', 'G': 'constexpr', 'GP': 'constexpr', 'D': 'constexpr', 'L': 'constexpr', 'PS': 'constexpr', 'PPS': 'constexpr', 'BQ': 'constexpr', 'BQC': 'constexpr', 'BKVC': 'constexpr', 'LANES': 'constexpr', 'SCALE': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {'HKV': 1, 'T': 1024, 'G': 5, 'GP': 8, 'D': 128, 'L': 1024, 'PS': 16, 'PPS': 64, 'BQ': 128, 'BQC': 64, 'BKVC': 512, 'LANES': 128, 'SCALE': 0.08838834764831845}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [655360], "memory": "dram", "sizes": [1, 1024, 5, 128], "strides": [640, 640, 128, 1], "readers": [{"loops": [], "reduced": [], "lanes": 1}]}, {"role": "in", "dtype": "bfloat16", "shape": [262144], "memory": "dram", "sizes": [1024, 2, 128], "strides": [256, 128, 1], "readers": [{"loops": [], "reduced": [], "lanes": 1}]}, {"role": "inout", "dtype": "bfloat16", "shape": [262144], "memory": "dram", "sizes": [64, 16, 2, 128], "strides": [4096, 256, 128, 1], "readers": []}, {"role": "in", "dtype": "int32", "shape": [1], "memory": "dram", "sizes": [1], "strides": [1], "readers": []}, {"role": "in", "dtype": "int32", "shape": [64], "memory": "dram", "sizes": [64], "strides": [1], "readers": [{"loops": [], "reduced": [], "lanes": 1}]}, {"role": "inout", "dtype": "bfloat16", "shape": [655360], "memory": "dram", "sizes": [1, 1024, 5, 128], "strides": [655360, 640, 128, 1], "readers": [{"loops": [[1024, 640], [640, 1]], "reduced": []}]}], "grid": [1, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/tmp/ptb/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _rpa_prefill_kernel(q_ptr, kv_ptr, c_ptr, lens_ptr, pages_ptr, o_ptr, HKV: tl.constexpr, T: tl.constexpr,
                        G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, L: tl.constexpr, PS: tl.constexpr,
                        PPS: tl.constexpr, BQ: tl.constexpr, BQC: tl.constexpr, BKVC: tl.constexpr,
                        LANES: tl.constexpr, SCALE: tl.constexpr):
    """Sequence pid's prompt of L tokens, its first kv_len live: v3's query blocks in order, each over the KV blocks up
    to it and both read one block ahead; the last one writes the prompt's K and V into the cache."""
    b = tl.program_id(0)
    n = tl.load(lens_ptr + b)
    NC: tl.constexpr = BQ // BQC
    LAST: tl.constexpr = L - BQ
    qs = _rpa_queries(q_ptr, b * L, HKV, T, G, GP, D, BQC, NC)
    kv0, ks, ws = _rpa_kv_block(kv_ptr, b * L, 0, HKV, D, BKVC), (), ()
    for h in tl.static_range(HKV):
        k0, w0 = tl.split(layout_constraint(kv0[h], lane_layout((1, 0, 2))))
        ks, ws = ks + (k0,), ws + (w0,)
    for first in range(0, LAST, BQ):
        ms, ls, accs = _rpa_empty(HKV, GP, D, BQC, NC, LANES)
        q_next = _rpa_queries(q_ptr, b * L + first + BQ, HKV, T, G, GP, D, BQC, NC)
        for start in range(0, first + BQ, BKVC):
            after = tl.where(start + BKVC < first + BQ, start + BKVC, 0)
            kvs, k_next, w_next = _rpa_kv_block(kv_ptr, b * L, after, HKV, D, BKVC), (), ()
            for h in tl.static_range(HKV):
                kb, wb = tl.split(layout_constraint(kvs[h], lane_layout((1, 0, 2))))
                k_next, w_next = k_next + (kb,), w_next + (wb,)
            ms, ls, accs = _rpa_attend(qs, ks, ws, ms, ls, accs, first, start, n, HKV, GP, BQC, NC, BKVC, SCALE)
            ks, ws = k_next, w_next
        _rpa_put_block(o_ptr, b * L + first, ls, accs, HKV, T, G, GP, D, BQC, NC)
        qs = q_next
    ml, ll, accl = _rpa_empty(HKV, GP, D, BQC, NC, LANES)
    for start in range(0, L, BKVC):
        pg = tl.load(pages_ptr + b * PPS + start // PS + tl.arange(0, BKVC // PS))
        after = tl.where(start + BKVC < L, start + BKVC, 0)
        kvs, k_next, w_next = _rpa_kv_block(kv_ptr, b * L, after, HKV, D, BKVC), (), ()
        for h in tl.static_range(HKV):
            kb, wb = tl.split(layout_constraint(kvs[h], lane_layout((1, 0, 2))))
            k_next, w_next = k_next + (kb,), w_next + (wb,)
        _rpa_write_block(c_ptr, pg, ks, ws, HKV, D, PS, BKVC)
        ml, ll, accl = _rpa_attend(qs, ks, ws, ml, ll, accl, LAST, start, n, HKV, GP, BQC, NC, BKVC, SCALE)
        ks, ws = k_next, w_next
    _rpa_put_block(o_ptr, b * L + LAST, ll, accl, HKV, T, G, GP, D, BQC, NC)

@triton.jit
def _rpa_queries(q_ptr, first, HKV: tl.constexpr, T: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
                 D: tl.constexpr, BQC: tl.constexpr, NC: tl.constexpr):
    """The query rows of the block at token `first`, piece by piece and head by head: GP a token, those past G zero."""
    r, rd = tl.arange(0, BQC * GP), tl.arange(0, D)
    qs = ()
    for c in tl.static_range(NC):
        for h in tl.static_range(HKV):
            if G == GP:
                at = (h * T + first + c * BQC) * G + r
                qs = qs + (tl.load(q_ptr + at[:, None] * D + rd[None, :]),)
            else:
                at, live = _rpa_heads_at(h * T + first + c * BQC, G, GP, D, BQC)
                qs = qs + (tl.reshape(tl.load(q_ptr + at, mask=live, other=0.0), (BQC * GP, D)),)
    return qs

@triton.jit
def _rpa_heads_at(token, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BQC: tl.constexpr):
    """The offsets (BQC, GP, D) of the heads of BQC tokens from `token` in a tensor of G heads a token, and which of
    them are there."""
    g = tl.arange(0, GP)[None, :, None]
    return ((token + tl.arange(0, BQC)[:, None, None]) * G + g) * D + tl.arange(0, D)[None, None, :], g < G

@triton.jit
def _rpa_kv_block(kv_ptr, base, start, HKV: tl.constexpr, D: tl.constexpr, BKVC: tl.constexpr):
    """The KV block at token `start`: every head's (BKVC, D, 2) of K and V."""
    r2 = tl.arange(0, 2 * D)
    kvs = ()
    for h in tl.static_range(HKV):
        at = (base + start + tl.arange(0, BKVC))[:, None] * (2 * HKV) + 2 * h
        kvs = kvs + (tl.permute(tl.reshape(tl.load(kv_ptr + at * D + r2[None, :]), (BKVC, 2, D)), (0, 2, 1)),)
    return kvs
from triton.language.extra.pytorchsim import layout_constraint as layout_constraint

@triton.constexpr_function
def lane_layout(order):
    """The machine's lanes along order[0], one element each, the lane count the target's; `order` is a Triton
    BlockedLayout order, the fastest dim first, so the rank is len(order) and a dim given last is each lane's
    outermost."""
    from pytorchsim_triton_compiler.contract import machine
    from triton.experimental.gluon.language._layouts import BlockedLayout
    order = [int(getattr(d, "value", d)) for d in getattr(order, "value", order)]
    rank = len(order)
    if sorted(order) != list(range(rank)):
        raise ValueError(f"lane_layout: {order} is no order of {rank} dims")
    tpw = [1] * rank
    tpw[order[0]] = machine.VECTORLANE_SIZE
    return BlockedLayout(size_per_thread=[1] * rank, threads_per_warp=tpw,
                         warps_per_cta=[1] * rank, order=order)

@triton.jit
def _rpa_empty(HKV: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BQC: tl.constexpr, NC: tl.constexpr,
               LANES: tl.constexpr):
    """A query block's state before its first KV block: (max, sum, accumulator) tuples. A row's max, sum and decay are
    LANES equal bf16 copies, as v3 keeps them."""
    ms, ls, accs = (), (), ()
    for i in tl.static_range(NC * HKV):
        ms = ms + (tl.full((BQC * GP, LANES), -1.0e30, dtype=tl.bfloat16),)
        ls = ls + (tl.zeros((BQC * GP, LANES), dtype=tl.bfloat16),)
        accs = accs + (tl.zeros((BQC * GP, D), dtype=tl.bfloat16),)
    return ms, ls, accs

@triton.jit
def _rpa_attend(qs, ks, ws, ms, ls, accs, first, start, n, HKV: tl.constexpr, GP: tl.constexpr,
                BQC: tl.constexpr, NC: tl.constexpr, BKVC: tl.constexpr, SCALE: tl.constexpr):
    """v3's attention_loop: each head's scores, with the p @ V of the head before it issued beside them."""
    key = start + tl.arange(0, BKVC)
    kts, vs = (), ()
    for h in tl.static_range(HKV):
        kts = kts + (tl.trans(ks[h]),)
        vs = vs + (tl.where(key[:, None] < n, ws[h], 0.0),)
    lives = ()
    for c in tl.static_range(NC):
        row = first + c * BQC + tl.arange(0, BQC * GP) // GP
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
def _rpa_softmax(s, live, m, l, SCALE: tl.constexpr):
    """v3's step 1 after the scores: (p, max, sum, decay), all in bf16."""
    s = tl.where(live, s * SCALE, -1.0e30)
    m_new = tl.maximum(m, tl.max(s, axis=1, keep_dims=True)).to(tl.bfloat16)
    p = tl.exp(s - _rpa_broadcast_minor(m_new, s.shape[1]).to(tl.float32)).to(tl.bfloat16)
    a = tl.exp(m - m_new)
    l = _rpa_accumulate(l, a, tl.sum(p, axis=1, keep_dims=True))
    return p, m_new, l, a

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
    return _rpa_broadcast_minor(a, x.shape[1]) * x + new.to(tl.bfloat16)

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
def _rpa_put_block(o_ptr, first, ls, accs, HKV: tl.constexpr, T: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
                   D: tl.constexpr, BQC: tl.constexpr, NC: tl.constexpr):
    """The query block's output, accumulator over sum, stored at token `first`, a token's G heads alone."""
    r, rd = tl.arange(0, BQC * GP), tl.arange(0, D)
    for c in tl.static_range(NC):
        for h in tl.static_range(HKV):
            acc, l = accs[c * HKV + h].to(tl.float32), _rpa_broadcast_minor(ls[c * HKV + h], D).to(tl.float32)
            out = (acc / l).to(o_ptr.dtype.element_ty)
            if G == GP:
                at = (h * T + first + c * BQC) * G + r
                tl.store(o_ptr + at[:, None] * D + rd[None, :], out)
            else:
                at, live = _rpa_heads_at(h * T + first + c * BQC, G, GP, D, BQC)
                tl.store(o_ptr + at, tl.reshape(out, (BQC, GP, D)), mask=live)

@triton.jit
def _rpa_write_block(c_ptr, pg, ks, vs, HKV: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
                     BKVC: tl.constexpr):
    """A KV block stored into its pages `pg`."""
    rd = tl.arange(0, D)
    slot = tl.reshape(pg[:, None] * PS + tl.arange(0, PS)[None, :], (BKVC,)) * (2 * HKV * D)
    for h in tl.static_range(HKV):
        tl.store(c_ptr + (slot[:, None] + (2 * h) * D + rd[None, :]), ks[h])
        tl.store(c_ptr + (slot[:, None] + (2 * h + 1) * D + rd[None, :]), vs[h])
