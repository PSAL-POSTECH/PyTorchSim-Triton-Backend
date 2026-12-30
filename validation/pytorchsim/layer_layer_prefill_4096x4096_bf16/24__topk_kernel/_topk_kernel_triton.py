

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['E', 'EP', 'K', 'KP', 'XBLOCK', 'LARGEST'], 'kernel_name': '_topk_kernel_7', 'backend_hash': '5DB9D83003877240C79D6D40BC0726A39846C73AADEE7CB46E215B9247442CFB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'x_ptr': '*fp32', 'v_ptr': '*fp32', 'i_ptr': '*i64', 'rows': 'i32', 'E': 'constexpr', 'EP': 'constexpr', 'K': 'constexpr', 'KP': 'constexpr', 'XBLOCK': 'constexpr', 'LARGEST': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {'E': 128, 'EP': 128, 'K': 8, 'KP': 8, 'XBLOCK': 128, 'LARGEST': True}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "float32", "shape": [524288], "memory": "dram", "sizes": [4096, 128], "strides": [128, 1]}, {"role": "inout", "dtype": "float32", "shape": [32768], "memory": "dram", "sizes": [4096, 8], "strides": [8, 1]}, {"role": "inout", "dtype": "int64", "shape": [32768], "memory": "dram", "sizes": [4096, 8], "strides": [8, 1]}], "grid": [32, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {"rows": 4096}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _topk_kernel(x_ptr, v_ptr, i_ptr, rows, E: tl.constexpr, EP: tl.constexpr, K: tl.constexpr,
                 KP: tl.constexpr, XBLOCK: tl.constexpr, LARGEST: tl.constexpr):
    r = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)[:, None]
    c = tl.arange(0, EP)[None, :]
    j = tl.arange(0, KP)[None, :]
    live = r < rows
    if LARGEST:
        spent = float("-inf")
    else:
        spent = float("inf")
    x = tl.load(x_ptr + r * E + c, mask=live & (c < E), other=spent)
    vals = tl.zeros([XBLOCK, KP], dtype=x.dtype)
    idxs = tl.zeros([XBLOCK, KP], dtype=tl.int32)
    for n in tl.static_range(K):
        if LARGEST:
            best = tl.max(x, axis=1)[:, None]
        else:
            best = tl.min(x, axis=1)[:, None]
        at = tl.min(tl.where(x == best, c, EP), axis=1)[:, None]
        vals = tl.where(j == n, best, vals)
        idxs = tl.where(j == n, at, idxs)
        x = tl.where(c == at, spent, x)
    out = live & (j < K)
    tl.store(v_ptr + r * K + j, vals, mask=out)
    tl.store(i_ptr + r * K + j, idxs.to(tl.int64), mask=out)
