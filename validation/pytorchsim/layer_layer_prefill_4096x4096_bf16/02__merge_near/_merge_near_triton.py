

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['L', 'D', 'LOGB', 'DESCENDING', 'FLOAT', 'FINAL'], 'kernel_name': '_merge_near_2', 'backend_hash': '5DB9D83003877240C79D6D40BC0726A39846C73AADEE7CB46E215B9247442CFB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'k_ptr': '*i64', 'j_ptr': '*i32', 'v_ptr': '*i64', 'i_ptr': '*i64', 'E': 'i32', 'N': 'i32', 'S': 'i32', 'L': 'constexpr', 'D': 'constexpr', 'LOGB': 'constexpr', 'DESCENDING': 'constexpr', 'FLOAT': 'constexpr', 'FINAL': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {'L': 128, 'D': 64, 'LOGB': 13, 'DESCENDING': False, 'FLOAT': False, 'FINAL': False}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "inout", "dtype": "int64", "shape": [32768], "memory": "dram", "sizes": [32768], "strides": [1]}, {"role": "inout", "dtype": "int32", "shape": [32768], "memory": "dram", "sizes": [32768], "strides": [1]}, {"role": "in", "dtype": "int64", "shape": [32768], "memory": "dram", "sizes": [32768], "strides": [1]}, {"role": "in", "dtype": "int64", "shape": [32768], "memory": "dram", "sizes": [32768], "strides": [1]}], "grid": [1, 4, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {"E": 32768, "N": 32768, "S": 14}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _merge_near(k_ptr, j_ptr, v_ptr, i_ptr, E, N, S, L: tl.constexpr, D: tl.constexpr,
                LOGB: tl.constexpr, DESCENDING: tl.constexpr, FLOAT: tl.constexpr,
                FINAL: tl.constexpr):
    """Stage S's compare-exchanges inside each block, below distance L * D; FINAL writes the
    sorted values and indices, else the keys and indices go back to the scratch."""
    row = tl.program_id(0)
    lane = tl.arange(0, L)[:, None]
    reg = tl.arange(0, D)[None, :]
    pos = tl.program_id(1) * (L * D) + reg * L + lane
    k64 = tl.load(k_ptr + row * N + pos)
    i = tl.load(j_ptr + row * N + pos)
    hi = (k64 >> 32).to(tl.int32)
    lo = k64.to(tl.int32)
    up = (pos & (1 << S)) == 0
    for j in tl.static_range(LOGB):
        hi, lo, i = _exchange(hi, lo, i, lane, reg, pos, up, 1 << (LOGB - 1 - j), L, D)
    k64 = (hi.to(tl.int64) << 32) | lo.to(tl.uint32, bitcast=True).to(tl.int64)
    if FINAL:
        _store_sorted(v_ptr, i_ptr, row * E + pos, pos < E, k64, i, DESCENDING, FLOAT)
    else:
        tl.store(k_ptr + row * N + pos, k64)
        tl.store(j_ptr + row * N + pos, i)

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
