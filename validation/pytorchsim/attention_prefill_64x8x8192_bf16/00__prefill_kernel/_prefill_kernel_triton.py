

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['HQ', 'G', 'LP', 'SP', 'DA', 'DB', 'DV', 'BQ', 'BKV', 'CAUSAL', 'SCALE', 'QROWS', 'KEYS', 'DW', 'VW', 'MKIND', 'QB', 'QH', 'QS', 'KB', 'KH', 'KS', 'VB', 'VH', 'VS', 'OB', 'OH', 'OS', 'MB', 'MH', 'MQ', 'MK'], 'kernel_name': '_prefill_kernel_0', 'backend_hash': '27097FCD86E4C8E2CF73E52FC7C18D75AD035859D389322D34D0E39D1B402EB2', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'q_ptr': '*bf16', 'k_ptr': '*bf16', 'v_ptr': '*bf16', 'o_ptr': '*bf16', 'm_ptr': 'constexpr', 'HQ': 'constexpr', 'G': 'constexpr', 'LP': 'constexpr', 'SP': 'constexpr', 'DA': 'constexpr', 'DB': 'constexpr', 'DV': 'constexpr', 'BQ': 'constexpr', 'BKV': 'constexpr', 'CAUSAL': 'constexpr', 'SCALE': 'constexpr', 'QROWS': 'constexpr', 'KEYS': 'constexpr', 'DW': 'constexpr', 'VW': 'constexpr', 'MKIND': 'constexpr', 'QB': 'constexpr', 'QH': 'constexpr', 'QS': 'constexpr', 'KB': 'constexpr', 'KH': 'constexpr', 'KS': 'constexpr', 'VB': 'constexpr', 'VH': 'constexpr', 'VS': 'constexpr', 'OB': 'constexpr', 'OH': 'constexpr', 'OS': 'constexpr', 'MB': 'constexpr', 'MH': 'constexpr', 'MQ': 'constexpr', 'MK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {'m_ptr': None, 'HQ': 64, 'G': 8, 'LP': 8192, 'SP': 8192, 'DA': 128, 'DB': 0, 'DV': 128, 'BQ': 1024, 'BKV': 1024, 'CAUSAL': True, 'SCALE': 0.08838834764831843, 'QROWS': 0, 'KEYS': 0, 'DW': 0, 'VW': 0, 'MKIND': 0, 'QB': 67108864, 'QH': 1048576, 'QS': 128, 'KB': 8388608, 'KH': 1048576, 'KS': 128, 'VB': 8388608, 'VH': 1048576, 'VS': 128, 'OB': 67108864, 'OH': 1048576, 'OS': 128, 'MB': 0, 'MH': 0, 'MQ': 0, 'MK': 0}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [67108864], "memory": "dram", "sizes": [1, 64, 8192, 128], "strides": [67108864, 1048576, 128, 1]}, {"role": "in", "dtype": "bfloat16", "shape": [8388608], "memory": "dram", "sizes": [1, 8, 8192, 128], "strides": [8388608, 1048576, 128, 1]}, {"role": "in", "dtype": "bfloat16", "shape": [8388608], "memory": "dram", "sizes": [1, 8, 8192, 128], "strides": [8388608, 1048576, 128, 1]}, {"role": "inout", "dtype": "bfloat16", "shape": [67108864], "memory": "dram", "sizes": [1, 64, 8192, 128], "strides": [67108864, 1048576, 128, 1]}], "grid": [64, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _prefill_kernel(q_ptr, k_ptr, v_ptr, o_ptr, m_ptr, HQ: tl.constexpr, G: tl.constexpr,
                    LP: tl.constexpr, SP: tl.constexpr, DA: tl.constexpr, DB: tl.constexpr,
                    DV: tl.constexpr, BQ: tl.constexpr, BKV: tl.constexpr, CAUSAL: tl.constexpr,
                    SCALE: tl.constexpr,
                    QROWS: tl.constexpr, KEYS: tl.constexpr, DW: tl.constexpr, VW: tl.constexpr,
                    MKIND: tl.constexpr,
                    QB: tl.constexpr, QH: tl.constexpr, QS: tl.constexpr, KB: tl.constexpr, KH: tl.constexpr,
                    KS: tl.constexpr, VB: tl.constexpr, VH: tl.constexpr, VS: tl.constexpr, OB: tl.constexpr,
                    OH: tl.constexpr, OS: tl.constexpr, MB: tl.constexpr = 0, MH: tl.constexpr = 0,
                    MQ: tl.constexpr = 0, MK: tl.constexpr = 0):
    """One (batch, query head) a program, LP query rows over SP keys; q, k, v, o and the MKIND (0: none) mask
    at m_ptr each by its batch, head and row strides, a row's last dimension contiguous, so a transposed view
    is read where it lies. QROWS, KEYS, DW and VW (0: none) are what the padding is masked back to."""
    pid = tl.program_id(0)
    b = pid // HQ
    h = pid % HQ
    qbase = b * QB + h * QH
    kbase = b * KB + (h // G) * KH
    vbase = b * VB + (h // G) * VH
    mbase = b * MB + h * MH
    rn = tl.arange(0, BKV)
    ra = tl.arange(0, DA)
    rv = tl.arange(0, DV)
    for qb in tl.static_range(LP // BQ):
        rm = qb * BQ + tl.arange(0, BQ)
        qp = q_ptr + qbase + rm[:, None] * QS + ra[None, :]
        if QROWS > 0 or DW > 0:
            q = tl.load(qp, mask=_within(rm, QROWS)[:, None] & _within(ra, DW)[None, :], other=0.0)
        else:
            q = tl.load(qp)
        qx = q
        if DB > 0:
            rb = tl.arange(0, DB)
            bp = q_ptr + qbase + rm[:, None] * QS + DA + rb[None, :]
            if QROWS > 0 or DW > 0:
                qx = tl.load(bp, mask=_within(rm, QROWS)[:, None] & _within(DA + rb, DW)[None, :], other=0.0)
            else:
                qx = tl.load(bp)
        m_i = tl.full((BQ,), -1.0e30, dtype=tl.float32)
        l_i = tl.zeros((BQ,), dtype=tl.float32)
        acc = tl.zeros((BQ, DV), dtype=tl.float32)
        if CAUSAL:
            for start in range(0, qb * BQ, BKV):
                m_i, l_i, acc = _attend(q, qx, m_i, l_i, acc, k_ptr, v_ptr, kbase, vbase, rm, start + rn,
                                        KS, VS, DA, DB, DV, SCALE, False, KEYS, DW, VW, QROWS, m_ptr, mbase,
                                        MQ, MK, MKIND)
            m_i, l_i, acc = _attend(q, qx, m_i, l_i, acc, k_ptr, v_ptr, kbase, vbase, rm, qb * BQ + rn,
                                    KS, VS, DA, DB, DV, SCALE, True, KEYS, DW, VW, QROWS, m_ptr, mbase,
                                    MQ, MK, MKIND)
        else:
            for start in range(0, SP, BKV):
                m_i, l_i, acc = _attend(q, qx, m_i, l_i, acc, k_ptr, v_ptr, kbase, vbase, rm, start + rn,
                                        KS, VS, DA, DB, DV, SCALE, False, KEYS, DW, VW, QROWS, m_ptr, mbase,
                                        MQ, MK, MKIND)
        op = o_ptr + b * OB + h * OH + rm[:, None] * OS + rv[None, :]
        out = (acc / l_i[:, None]).to(o_ptr.dtype.element_ty)
        if QROWS > 0 or VW > 0:
            tl.store(op, out, mask=_within(rm, QROWS)[:, None] & _within(rv, VW)[None, :])
        else:
            tl.store(op, out)

@triton.jit
def _within(i, limit: tl.constexpr):
    """Which of `i` a padded tile really holds: those under `limit`, or all of them where it is 0."""
    return i < limit if limit > 0 else i >= 0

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
