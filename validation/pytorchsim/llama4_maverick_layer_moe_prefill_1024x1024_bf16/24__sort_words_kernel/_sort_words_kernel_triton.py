

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['E', 'EP', 'K', 'WORDS', 'LOG', 'LOG_WORDS', 'ROWS', 'XBLOCK'], 'kernel_name': '_sort_words_kernel_1', 'backend_hash': '183D1C3B2EC6C3B2FD121D97320D030AE2187FC807AD0F71B3607C29C9229779', 'assert_indirect_indexing': False, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'x_ptr': '*i32', 'w_ptr': '*i32', 'E': 'constexpr', 'EP': 'constexpr', 'K': 'constexpr', 'WORDS': 'constexpr', 'LOG': 'constexpr', 'LOG_WORDS': 'constexpr', 'ROWS': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {'E': 128, 'EP': 128, 'K': 1, 'WORDS': 8, 'LOG': 7, 'LOG_WORDS': 3, 'ROWS': 1024, 'XBLOCK': 128}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "int32", "shape": [131072], "memory": "scratchpad", "sizes": [1024, 128], "strides": [128, 1], "assigned": true, "readers": [{"loops": [], "reduced": [], "lanes": 1}]}, {"role": "inout", "dtype": "int32", "shape": [1024], "memory": "scratchpad", "sizes": [1024, 1], "strides": [1, 1], "assigned": true, "readers": [{"loops": [[1024, 1]], "reduced": []}, {"loops": [[1024, 1]], "reduced": []}, {"loops": [[1024, 1]], "reduced": []}]}], "grid": [8, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/tmp/ptb/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _sort_words_kernel(x_ptr, w_ptr, E: tl.constexpr, EP: tl.constexpr, K: tl.constexpr, WORDS: tl.constexpr,
                       LOG: tl.constexpr, LOG_WORDS: tl.constexpr, ROWS: tl.constexpr, XBLOCK: tl.constexpr):
    """_sort_kernel's network on rows of single words, the largest first; the first K are stored."""
    N: tl.constexpr = EP // WORDS
    r = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:, None]
    c = tl.arange(0, EP)[None, :]
    live = r < ROWS
    x = tl.load(x_ptr + r * E + c, mask=live & (c < E), other=-0x80000000)
    x = pytorchsim_extra.layout_constraint(x, pytorchsim_extra.lane_layout((1, 0)))
    x = pytorchsim_extra.layout_constraint(x, pytorchsim_extra.lane_layout((0, 1)))
    w = tl.arange(0, WORDS)[None, :]
    t = _registers(x, LOG - LOG_WORDS)
    for s in tl.static_range(LOG):
        for j in tl.static_range(s, -1, -1):
            at = tl.broadcast_to(w ^ (1 << j), (XBLOCK, WORDS))
            at = pytorchsim_extra.layout_constraint(at, pytorchsim_extra.lane_layout((0, 1)))
            for n in tl.static_range(N):
                if j < LOG_WORDS:
                    pos = n * WORDS + w
                    far = tl.gather(t[n], at, 1)
                    first = (((pos >> j) ^ (pos >> (s + 1))) & 1) == 0
                    t = t[:n] + (tl.where(first, tl.maximum(t[n], far), tl.minimum(t[n], far)),) + t[n + 1:]
                elif (n >> (j - LOG_WORDS)) % 2 == 0:
                    t = _order_at(t, n, n + (1 << (j - LOG_WORDS)), (n >> (s + 1 - LOG_WORDS)) % 2 == 0)
    for n in tl.static_range((K + WORDS - 1) // WORDS):
        x, c = t[n], w
        for l in tl.static_range(1, LOG_WORDS + 1):
            if K - n * WORDS <= WORDS >> l:
                x, _ = _halves(x)
                c = tl.arange(0, WORDS >> l)[None, :]
        tl.store(w_ptr + r * K + n * WORDS + c, x, mask=live & (n * WORDS + c < K))
import triton.language.extra.pytorchsim as pytorchsim_extra

@triton.jit
def _registers(x, LOG: tl.constexpr):
    """The 2^LOG parts of a [rows, columns] tile along its columns, a tile each."""
    t = (x,)
    for l in tl.static_range(LOG):
        half = ()
        for n in tl.static_range(1 << l):
            a, b = _halves(t[n])
            half = half + (a, b)
        t = half
    return t

@triton.jit
def _halves(x):
    """The halves of a [rows, columns] tile along its columns."""
    return tl.split(tl.permute(tl.reshape(x, (x.shape[0], 2, x.shape[1] // 2)), (0, 2, 1)))

@triton.jit
def _order_at(t, a: tl.constexpr, b: tl.constexpr, FIRST: tl.constexpr):
    """The registers `t` with the larger of each pair at a < b in a if FIRST, else in b."""
    high, low = tl.maximum(t[a], t[b]), tl.minimum(t[a], t[b])
    if FIRST:
        return t[:a] + (high,) + t[a + 1:b] + (low,) + t[b + 1:]
    return t[:a] + (low,) + t[a + 1:b] + (high,) + t[b + 1:]
