

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['HKV', 'G', 'GP', 'S', 'SP', 'D', 'DA', 'DB', 'DV', 'DVT', 'BKV', 'SCALE', 'KEYS', 'DW', 'VW', 'MKIND', 'MB', 'MH', 'MK'], 'kernel_name': '_decode_kernel_0', 'backend_hash': '27097FCD86E4C8E2CF73E52FC7C18D75AD035859D389322D34D0E39D1B402EB2', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'q_ptr': '*bf16', 'k_ptr': '*bf16', 'v_ptr': '*bf16', 'o_ptr': '*bf16', 'm_ptr': 'constexpr', 'HKV': 'constexpr', 'G': 'constexpr', 'GP': 'constexpr', 'S': 'constexpr', 'SP': 'constexpr', 'D': 'constexpr', 'DA': 'constexpr', 'DB': 'constexpr', 'DV': 'constexpr', 'DVT': 'constexpr', 'BKV': 'constexpr', 'SCALE': 'constexpr', 'KEYS': 'constexpr', 'DW': 'constexpr', 'VW': 'constexpr', 'MKIND': 'constexpr', 'MB': 'constexpr', 'MH': 'constexpr', 'MK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {'m_ptr': None, 'HKV': 8, 'G': 4, 'GP': 16, 'S': 8192, 'SP': 8192, 'D': 128, 'DA': 128, 'DB': 0, 'DV': 128, 'DVT': 128, 'BKV': 2048, 'SCALE': 0.08838834764831843, 'KEYS': 0, 'DW': 0, 'VW': 0, 'MKIND': 0, 'MB': 0, 'MH': 0, 'MK': 0}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [4096], "memory": "dram", "sizes": [1, 32, 1, 128], "strides": [4096, 128, 128, 1]}, {"role": "in", "dtype": "bfloat16", "shape": [8388608], "memory": "dram", "sizes": [1, 8, 8192, 128], "strides": [8388608, 1048576, 128, 1]}, {"role": "in", "dtype": "bfloat16", "shape": [8388608], "memory": "dram", "sizes": [1, 8, 8192, 128], "strides": [8388608, 1048576, 128, 1]}, {"role": "inout", "dtype": "bfloat16", "shape": [4096], "memory": "dram", "sizes": [1, 32, 1, 128], "strides": [4096, 128, 128, 1]}], "grid": [8, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _decode_kernel(q_ptr, k_ptr, v_ptr, o_ptr, m_ptr, HKV: tl.constexpr, G: tl.constexpr,
                   GP: tl.constexpr, S: tl.constexpr, SP: tl.constexpr, D: tl.constexpr,
                   DA: tl.constexpr, DB: tl.constexpr, DV: tl.constexpr, DVT: tl.constexpr,
                   BKV: tl.constexpr, SCALE: tl.constexpr, KEYS: tl.constexpr, DW: tl.constexpr,
                   VW: tl.constexpr, MKIND: tl.constexpr = 0, MB: tl.constexpr = 0,
                   MH: tl.constexpr = 0, MK: tl.constexpr = 0):
    """q and K rows are D wide and covered by DA + DB (DB 0, or MLA's rope part), V rows DVT covered by DV; a
    row is a query head, so the MKIND (0: none) mask at m_ptr is read at the head its row is, its one query
    row at 0. The KV steps run to SP, and KEYS, DW, VW (0: none) are what that padding is masked back to."""
    pid = tl.program_id(0)
    rg = tl.arange(0, GP)
    ra = tl.arange(0, DA)
    rv = tl.arange(0, DV)
    rows = rg[:, None] < G
    qbase = pid * (G * D)
    kbase = pid * (S * D)
    vbase = pid * (S * DVT)
    mbase = (pid // HKV) * MB + ((pid % HKV) * G + tl.where(rows, rg[:, None], 0)) * MH
    pos = tl.full((GP,), S - 1, dtype=tl.int32)
    qp = q_ptr + qbase + rg[:, None] * D + ra[None, :]
    if DW > 0:
        q = tl.load(qp, mask=rows & (ra < DW)[None, :], other=0.0)
    else:
        q = tl.load(qp, mask=rows, other=0.0)
    qx = q
    if DB > 0:
        rb = tl.arange(0, DB)
        bp = q_ptr + qbase + rg[:, None] * D + DA + rb[None, :]
        if DW > 0:
            qx = tl.load(bp, mask=rows & (DA + rb < DW)[None, :], other=0.0)
        else:
            qx = tl.load(bp, mask=rows, other=0.0)
    m_i = tl.full((GP,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((GP,), dtype=tl.float32)
    acc = tl.zeros((GP, DV), dtype=tl.float32)
    for start in range(0, SP, BKV):
        m_i, l_i, acc = _attend(q, qx, m_i, l_i, acc, k_ptr, v_ptr, kbase, vbase, pos,
                                start + tl.arange(0, BKV), D, DVT, DA, DB, DV, SCALE,
                                False, KEYS, DW, VW, 0, m_ptr, mbase, 0, MK, MKIND)
    op = o_ptr + pid * (G * DVT) + rg[:, None] * DVT + rv[None, :]
    out = (acc / l_i[:, None]).to(o_ptr.dtype.element_ty)
    if VW > 0:
        tl.store(op, out, mask=rows & (rv < VW)[None, :])
    else:
        tl.store(op, out, mask=rows)

@triton.jit
def _attend(q, qx, m_i, l_i, acc, k_ptr, v_ptr, kbase, vbase, rm, n, KS: tl.constexpr, VS: tl.constexpr,
            DA: tl.constexpr, DB: tl.constexpr, DV: tl.constexpr, SCALE: tl.constexpr, DIAG: tl.constexpr,
            KEYS: tl.constexpr, DW: tl.constexpr, VW: tl.constexpr, QROWS: tl.constexpr, m_ptr=None, mbase=0,
            MQ: tl.constexpr = 0, MK: tl.constexpr = 0, MKIND: tl.constexpr = 0):
    """One KV block's online-softmax step for query rows `rm`, keys `n` (a key KS, a value VS apart): DIAG
    keeps the keys at or before the row, MKIND 1/2 those a boolean or additive mask at m_ptr allows, KEYS and
    DW/VW those a padded tile has (0: none)."""
    ra = tl.arange(0, DA)
    rv = tl.arange(0, DV)
    kp = k_ptr + kbase + n[None, :] * KS + ra[:, None]
    vp = v_ptr + vbase + n[:, None] * VS + rv[None, :]
    if KEYS > 0 or DW > 0:
        kt = tl.load(kp, mask=_within(n, KEYS)[None, :] & _within(ra, DW)[:, None], other=0.0)
    else:
        kt = tl.load(kp)
    if KEYS > 0 or VW > 0:
        v = tl.load(vp, mask=_within(n, KEYS)[:, None] & _within(rv, VW)[None, :], other=0.0)
    else:
        v = tl.load(vp)
    qk = tl.dot(q, kt, out_dtype=tl.float32)
    if DB > 0:
        rb = tl.arange(0, DB)
        bp = k_ptr + kbase + n[None, :] * KS + DA + rb[:, None]
        if KEYS > 0 or DW > 0:
            kx = tl.load(bp, mask=_within(n, KEYS)[None, :] & _within(DA + rb, DW)[:, None], other=0.0)
        else:
            kx = tl.load(bp)
        qk += tl.dot(qx, kx, out_dtype=tl.float32)
    qk = qk * SCALE
    if MKIND > 0:
        mp = m_ptr + mbase + rm[:, None] * MQ + n[None, :] * MK
        live = _within(rm, QROWS)[:, None] & _within(n, KEYS)[None, :]
    if MKIND == 1:
        keep = tl.load(mp, mask=live, other=1) != 0
        qk = tl.where(keep, qk, -1.0e30)
    elif MKIND == 2:
        bias = tl.load(mp, mask=live, other=0.0).to(tl.float32)
        keep = bias > -1.0e30
        qk = tl.where(keep, qk + bias, -1.0e30)
    if KEYS > 0:
        qk = tl.where(n[None, :] < KEYS, qk, -1.0e30)
    if DIAG:
        qk = tl.where(rm[:, None] >= n[None, :], qk, -1.0e30)
    m_new = tl.maximum(m_i, tl.max(qk, axis=1))
    alpha = tl.exp(m_i - m_new)
    p = tl.exp(qk - m_new[:, None])
    if MKIND > 0:
        p = tl.where(keep, p, 0.0)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, out_dtype=tl.float32)
    return m_new, l_i, acc

@triton.jit
def _within(i, limit: tl.constexpr):
    """Which of `i` a padded tile really holds: those under `limit`, or all of them where it is 0."""
    return i < limit if limit > 0 else i >= 0
