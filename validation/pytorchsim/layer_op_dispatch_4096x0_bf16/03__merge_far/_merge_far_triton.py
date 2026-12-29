

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['L', 'D'], 'kernel_name': '_merge_far_3', 'backend_hash': '27097FCD86E4C8E2CF73E52FC7C18D75AD035859D389322D34D0E39D1B402EB2', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'k_ptr': '*i64', 'j_ptr': '*i32', 'N': 'i32', 'S': 'i32', 'DIST': 'i32', 'L': 'constexpr', 'D': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {'L': 128, 'D': 64}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "inout", "dtype": "int64", "shape": [32768], "memory": "dram", "sizes": [32768], "strides": [1]}, {"role": "inout", "dtype": "int32", "shape": [32768], "memory": "dram", "sizes": [32768], "strides": [1]}], "grid": [1, 2, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {"N": 32768, "S": 15, "DIST": 16384}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _merge_far(k_ptr, j_ptr, N, S, DIST, L: tl.constexpr, D: tl.constexpr):
    """Stage S's compare-exchange at distance DIST, a block or more: one block of the pairs' lower
    halves against the block DIST above it, element by element."""
    row = tl.program_id(0)
    q = tl.program_id(1) * (L * D)
    t = tl.arange(0, D)[None, :] * L + tl.arange(0, L)[:, None]
    pos = (q // DIST) * (2 * DIST) + q % DIST + t
    at = row * N + pos
    k = tl.load(k_ptr + at)
    kp = tl.load(k_ptr + at + DIST)
    i = tl.load(j_ptr + at)
    ip = tl.load(j_ptr + at + DIST)
    hi, hp = (k >> 32).to(tl.int32), (kp >> 32).to(tl.int32)
    lo, lp = k.to(tl.int32), kp.to(tl.int32)
    lou, lpu = lo.to(tl.uint32, bitcast=True), lp.to(tl.uint32, bitcast=True)
    less = (hi < hp) | ((hi == hp) & ((lou < lpu) | ((lo == lp) & (i < ip))))
    take = less == ((pos & (1 << S)) == 0)
    tl.store(k_ptr + at, tl.where(take, k, kp))
    tl.store(k_ptr + at + DIST, tl.where(take, kp, k))
    tl.store(j_ptr + at, tl.where(take, i, ip))
    tl.store(j_ptr + at + DIST, tl.where(take, ip, i))
