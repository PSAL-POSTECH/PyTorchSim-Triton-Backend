

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['L', 'D', 'LOG', 'DESCENDING', 'FLOAT'], 'kernel_name': '_sort_kernel_0', 'backend_hash': '27097FCD86E4C8E2CF73E52FC7C18D75AD035859D389322D34D0E39D1B402EB2', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'x_ptr': '*i64', 'v_ptr': '*i64', 'i_ptr': '*i64', 'E': 'i32', 'L': 'constexpr', 'D': 'constexpr', 'LOG': 'constexpr', 'DESCENDING': 'constexpr', 'FLOAT': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {'L': 128, 'D': 32, 'LOG': 12, 'DESCENDING': False, 'FLOAT': False}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "int64", "shape": [4096], "memory": "dram", "sizes": [4096], "strides": [1]}, {"role": "inout", "dtype": "int64", "shape": [4096], "memory": "dram", "sizes": [4096], "strides": [1]}, {"role": "inout", "dtype": "int64", "shape": [4096], "memory": "dram", "sizes": [4096], "strides": [1]}], "grid": [1, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {"E": 4096}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _sort_kernel(x_ptr, v_ptr, i_ptr, E, L: tl.constexpr, D: tl.constexpr, LOG: tl.constexpr,
                 DESCENDING: tl.constexpr, FLOAT: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, L)[:, None]
    reg = tl.arange(0, D)[None, :]
    pos = reg * L + lane
    live = pos < E
    k64 = _keys(x_ptr, row * E + pos, live, DESCENDING, FLOAT)
    hi = (k64 >> 32).to(tl.int32)
    lo = k64.to(tl.int32)
    i = pos.to(tl.int32)
    for s in tl.static_range(1, LOG + 1):
        up = (pos & (1 << s)) == 0
        for j in tl.static_range(s):
            hi, lo, i = _exchange(hi, lo, i, lane, reg, pos, up, 1 << (s - 1 - j), L, D)
    k64 = (hi.to(tl.int64) << 32) | lo.to(tl.uint32, bitcast=True).to(tl.int64)
    _store_sorted(v_ptr, i_ptr, row * E + pos, live, k64, i, DESCENDING, FLOAT)

@triton.jit
def _keys(x_ptr, at, live, DESCENDING: tl.constexpr, FLOAT: tl.constexpr):
    """The ordered int64 keys at `at` (float bits made ordered, flipped when descending), the
    largest key past the row's end."""
    if FLOAT:
        got = tl.load(x_ptr + at, mask=live, other=0.0)
        bits = tl.where(got != got, 0x7FC00000, tl.where(got == 0, 0, got.to(tl.int32, bitcast=True)))
        k64 = (bits ^ ((bits >> 31) & 0x7FFFFFFF)).to(tl.int64)
    else:
        k64 = tl.load(x_ptr + at, mask=live, other=0).to(tl.int64)
    if DESCENDING:
        k64 = ~k64
    return tl.where(live, k64, 0x7FFFFFFFFFFFFFFF)

@triton.jit
def _exchange(hi, lo, i, lane, reg, pos, up, STEP: tl.constexpr, L: tl.constexpr, D: tl.constexpr):
    """One compare-exchange of the network at distance STEP inside the [L, D] tile; `up` where the
    pair is put in ascending order."""
    if STEP < L:
        at = tl.broadcast_to(lane ^ STEP, (L, D))
        hp = tl.gather(hi, at, 0)
        lp = tl.gather(lo, at, 0)
        ip = tl.gather(i, at, 0)
    else:
        at = tl.broadcast_to(reg ^ (STEP // L), (L, D))
        hp = tl.gather(hi, at, 1)
        lp = tl.gather(lo, at, 1)
        ip = tl.gather(i, at, 1)
    lower = (pos & STEP) == 0
    lou, lpu = lo.to(tl.uint32, bitcast=True), lp.to(tl.uint32, bitcast=True)
    less = (hi < hp) | ((hi == hp) & ((lou < lpu) | ((lo == lp) & (i < ip))))
    take = (less == lower) == up
    return tl.where(take, hi, hp), tl.where(take, lo, lp), tl.where(take, i, ip)

@triton.jit
def _store_sorted(v_ptr, i_ptr, at, live, k64, i, DESCENDING: tl.constexpr, FLOAT: tl.constexpr):
    """The keys back as the input's values, and the indices as int64, where `live`."""
    if DESCENDING:
        k64 = ~k64
    if FLOAT:
        bits = k64.to(tl.int32)
        val = (bits ^ ((bits >> 31) & 0x7FFFFFFF)).to(tl.float32, bitcast=True)
    else:
        val = k64
    tl.store(v_ptr + at, val.to(v_ptr.dtype.element_ty), mask=live)
    tl.store(i_ptr + at, i.to(tl.int64), mask=live)
