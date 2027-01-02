

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['HKV', 'G', 'GP', 'D', 'PS', 'PPS', 'BKV', 'SCALE', 'HAS_V_SCALE', 'V_SCALE', 'AHEAD', 'W'], 'kernel_name': '_rpa_decode_kernel_0', 'backend_hash': '183D1C3B2EC6C3B2FD121D97320D030AE2187FC807AD0F71B3607C29C9229779', 'assert_indirect_indexing': False, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'q_ptr': '*bf16', 'k_ptr': '*bf16', 'v_ptr': '*bf16', 'c_ptr': '*bf16', 'lens_ptr': '*i32', 'pages_ptr': '*i32', 'o_ptr': '*bf16', 'HKV': 'constexpr', 'G': 'constexpr', 'GP': 'constexpr', 'D': 'constexpr', 'PS': 'constexpr', 'PPS': 'constexpr', 'BKV': 'constexpr', 'SCALE': 'constexpr', 'HAS_V_SCALE': 'constexpr', 'V_SCALE': 'constexpr', 'AHEAD': 'constexpr', 'W': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {'HKV': 1, 'G': 5, 'GP': 8, 'D': 128, 'PS': 16, 'PPS': 64, 'BKV': 1024, 'SCALE': 0.08838834764831845, 'HAS_V_SCALE': False, 'V_SCALE': 1.0, 'AHEAD': 2, 'W': 1}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [640], "memory": "dram", "sizes": [5, 128], "strides": [128, 1], "assigned": true, "readers": [{"loops": [], "reduced": [], "lanes": 1}]}, {"role": "in", "dtype": "bfloat16", "shape": [128], "memory": "dram", "sizes": [128], "strides": [1], "assigned": true, "readers": [{"loops": [], "reduced": [], "lanes": 1}]}, {"role": "in", "dtype": "bfloat16", "shape": [128], "memory": "dram", "sizes": [128], "strides": [1], "assigned": true, "readers": [{"loops": [], "reduced": [], "lanes": 1}]}, {"role": "inout", "dtype": "bfloat16", "shape": [262144], "memory": "dram", "sizes": [64, 16, 2, 128], "strides": [4096, 256, 128, 1], "readers": []}, {"role": "in", "dtype": "int32", "shape": [1], "memory": "dram", "sizes": [1], "strides": [1], "readers": []}, {"role": "in", "dtype": "int32", "shape": [64], "memory": "dram", "sizes": [64], "strides": [1], "readers": [{"loops": [], "reduced": [], "lanes": 1}]}, {"role": "inout", "dtype": "bfloat16", "shape": [640], "memory": "dram", "sizes": [1, 5, 128], "strides": [640, 128, 1], "readers": [{"loops": [[640, 1]], "reduced": []}]}], "grid": [1, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/tmp/ptb/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _rpa_decode_kernel(q_ptr, k_ptr, v_ptr, c_ptr, lens_ptr, pages_ptr, o_ptr, HKV: tl.constexpr,
                       G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, PS: tl.constexpr,
                       PPS: tl.constexpr, BKV: tl.constexpr, SCALE: tl.constexpr,
                       HAS_V_SCALE: tl.constexpr, V_SCALE: tl.constexpr, AHEAD: tl.constexpr, W: tl.constexpr):
    """Sequence pid, block by block as v3 runs a decode, W KV heads at a time: every head's query and new token read
    first, each group's K and V read AHEAD + 1 groups before it is computed; then the new K and V stored at token
    kv_len - 1. The score scaled by SCALE and p @ V by V_SCALE."""
    b = tl.program_id(0)
    rd = tl.arange(0, D)
    rg = tl.arange(0, GP)
    rows = rg[:, None] < G
    NP: tl.constexpr = HKV // W
    NI: tl.constexpr = PPS * PS // BKV * NP
    pos = tl.load(lens_ptr + b) - 1  # first: the first block computed needs it
    qs, kns, vns = (), (), ()
    for h in tl.static_range(HKV):
        q, kn, vn = _rpa_new_token(q_ptr, k_ptr, v_ptr, b, h, HKV, G, GP, D)
        qs, kns, vns = qs + (q,), kns + (kn,), vns + (vn,)
    ahead = ()
    for k in tl.static_range(AHEAD + 1):
        if k < NI:
            ahead = ahead + (_rpa_pair_kv(c_ptr, pages_ptr, b, k, HKV, W, D, PS, PPS, BKV),)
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
                ahead = ahead + (_rpa_pair_kv(c_ptr, pages_ptr, b, i * NP + hp + AHEAD + 1, HKV, W, D, PS, PPS, BKV),)
            kvs = ahead[0]
            ahead = _rest(ahead)
            kbs, vbs, ss, mos, mns, als, ps, lns, acs = (), (), (), (), (), (), (), (), ()
            for j in tl.static_range(W):
                kb, vb = tl.split(layout_constraint(tl.permute(kvs[j], (0, 2, 1)), lane_layout((1, 0, 2))))
                kbs, vbs = kbs + (kb,), vbs + (vb,)
            for j in tl.static_range(W):
                ss = ss + (_rpa_scores(qs[W * hp + j], kbs[j], live, SCALE),)
            for j in tl.static_range(W):
                if i == 0:
                    mos = mos + (_rpa_new_score(qs[W * hp + j], kns[W * hp + j], SCALE),)
                else:
                    mos = mos + (ms[W * hp + j],)
            for j in tl.static_range(W):
                mns = mns + (tl.maximum(mos[j], tl.max(ss[j], axis=1)),)
            for j in tl.static_range(W):
                als = als + (tl.exp(mos[j] - mns[j]),)
            for j in tl.static_range(W):
                ps = ps + (tl.exp(ss[j] - mns[j][:, None]),)
            for j in tl.static_range(W):
                lns = lns + (ls[W * hp + j] * als[j] + tl.sum(ps[j], axis=1),)
            for j in tl.static_range(W):
                v0 = tl.where(live[:, None], vbs[j], 0.0)
                acs = acs + (_rpa_pv(ps[j], v0, accs[W * hp + j], als[j], HAS_V_SCALE, V_SCALE),)
            ls, ms, accs = _put(ls, W * hp, lns), _put(ms, W * hp, mns), _put(accs, W * hp, acs)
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
def _rpa_pair_kv(c_ptr, pages_ptr, b, it: tl.constexpr, HKV: tl.constexpr, W: tl.constexpr, D: tl.constexpr,
                 PS: tl.constexpr, PPS: tl.constexpr, BKV: tl.constexpr):
    """Item `it` of a sequence's blocks times groups of W heads: the K and V rows of its heads in its block."""
    pg = _rpa_pages(pages_ptr, b, (it // (HKV // W)) * BKV, PPS, PS, BKV)
    out = ()
    for j in tl.static_range(W):
        out = out + (_rpa_block_kv(c_ptr, pg, W * (it % (HKV // W)) + j, HKV, D, PS, BKV),)
    return out

@triton.jit
def _rpa_pages(pages_ptr, b, start, PPS: tl.constexpr, PS: tl.constexpr, BKV: tl.constexpr):
    """The page table's entries of sequence b's block of BKV tokens from token `start`."""
    return tl.load(pages_ptr + b * PPS + start // PS + tl.arange(0, BKV // PS))

@triton.jit
def _rpa_block_kv(c_ptr, pg, h, HKV: tl.constexpr, D: tl.constexpr, PS: tl.constexpr, BKV: tl.constexpr):
    """KV head h's K and V rows of the block whose pages are `pg`, gathered from all of them, (BKV, 2, D)."""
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
def _rpa_scores(q, kb, live, SCALE: tl.constexpr):
    """One block's scores q @ K^T of a head, scaled and masked to its live tokens."""
    s = tl.dot(q, tl.trans(kb.to(tl.bfloat16)), out_dtype=tl.float32) * SCALE
    return tl.where(live[None, :], s, -1.0e30)

@triton.jit
def _rpa_new_score(q, kn, SCALE: tl.constexpr):
    """A head's score of its new token, the running max before its first block."""
    return tl.sum(q.to(tl.float32) * kn.to(tl.float32)[None, :], axis=1) * SCALE

@triton.jit
def _rpa_pv(p, vb, acc, alpha, HAS_V_SCALE: tl.constexpr, V_SCALE: tl.constexpr):
    """The accumulator rescaled by alpha plus one block's p @ V, scaled by V_SCALE."""
    pv = tl.dot(p.to(tl.bfloat16), vb.to(tl.bfloat16), out_dtype=tl.float32)
    if HAS_V_SCALE:
        pv = pv * V_SCALE
    return acc * alpha[:, None] + pv

@triton.jit
def _put(t, at: tl.constexpr, xs):
    """The tuple `t` with those of `xs` in place of its entries from `at` on."""
    out = ()
    for i in tl.static_range(len(t)):
        if at <= i and i < at + len(xs):
            out = out + (xs[i - at],)
        else:
            out = out + (t[i],)
    return out
