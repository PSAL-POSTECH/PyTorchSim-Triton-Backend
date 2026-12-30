

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.user_autotune(
    configs=[],
    inductor_meta={'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'declared_constexpr_names': ['sbg', 'sbk', 'sbn', 'K', 'KP', 'N', 'G', 'BM', 'BN', 'BK'], 'kernel_name': '_grouped_mm_kernel_8', 'backend_hash': '5DB9D83003877240C79D6D40BC0726A39846C73AADEE7CB46E215B9247442CFB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    triton_meta={'signature': {'a_ptr': '*bf16', 'b_ptr': '*bf16', 'group_ptr': '*i64', 'offs_ptr': '*i32', 'c_ptr': '*bf16', 'sbg': 'constexpr', 'sbk': 'constexpr', 'sbn': 'constexpr', 'K': 'constexpr', 'KP': 'constexpr', 'N': 'constexpr', 'G': 'constexpr', 'BM': 'constexpr', 'BN': 'constexpr', 'BK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {'sbg': 3145728, 'sbk': 1536, 'sbn': 1, 'K': 2048, 'KP': 2048, 'N': 1536, 'G': 128, 'BM': 128, 'BN': 512, 'BK': 2048}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [67108864], "memory": "dram", "sizes": [32768, 2048], "strides": [2048, 1]}, {"role": "in", "dtype": "bfloat16", "shape": [402653184], "memory": "dram", "sizes": [128, 2048, 1536], "strides": [3145728, 1536, 1]}, {"role": "in", "dtype": "int64", "shape": [128], "memory": "dram", "sizes": [128], "strides": [1]}, {"role": "in", "dtype": "int32", "shape": [128], "memory": "dram", "sizes": [128], "strides": [1]}, {"role": "inout", "dtype": "bfloat16", "shape": [50331648], "memory": "dram", "sizes": [32768, 1536], "strides": [1536, 1]}], "grid": [128, 3, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
    filename=__file__,
    custom_kernel=True,
)
@triton.jit
def _grouped_mm_kernel(a_ptr, b_ptr, group_ptr, offs_ptr, c_ptr,
                       sbg: tl.constexpr, sbk: tl.constexpr, sbn: tl.constexpr, K: tl.constexpr, KP: tl.constexpr,
                       N: tl.constexpr, G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """Group g, the program_id(0)-th group with rows (rows offs[g-1]:offs[g]): its rows times B[g], BM rows at a
    time, a B tile of all of K (BK == KP) read once for the group, as v6e's grouped matmul reads each weight once.
    A program past the last such group has g == G and reads nothing."""
    pid = tl.program_id(0)
    pid_n = tl.program_id(1)
    g = tl.load(group_ptr + pid)
    live_g = g < G
    s0 = tl.load(offs_ptr + g - 1, mask=live_g & (g > 0), other=0)
    nr = tl.load(offs_ptr + g, mask=live_g, other=0) - s0
    bg = b_ptr + g.to(tl.int64) * sbg
    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    ncols = rn < N
    rk = tl.arange(0, BK)
    if BK == KP:
        if nr > 0:
            b = tl.load(bg + rk[:, None] * sbk + rn[None, :] * sbn,
                        mask=(rk < K)[:, None] & ncols[None, :], other=0.0)
            for m0 in range(0, nr, BM):
                rows = s0 + m0 + rm
                live = (m0 + rm) < nr
                a = tl.load(a_ptr + rows[:, None] * K + rk[None, :], mask=live[:, None] & (rk < K)[None, :],
                            other=0.0)
                acc = tl.dot(a, b)
                tl.store(c_ptr + rows[:, None] * N + rn[None, :], acc.to(c_ptr.dtype.element_ty),
                         mask=live[:, None] & ncols[None, :])
    else:
        for m0 in range(0, nr, BM):
            rows = s0 + m0 + rm
            live = (m0 + rm) < nr
            acc = tl.zeros((BM, BN), dtype=tl.float32)
            for k0 in range(0, KP, BK):
                kk = k0 + rk
                a = tl.load(a_ptr + rows[:, None] * K + kk[None, :], mask=live[:, None] & (kk < K)[None, :],
                            other=0.0)
                b = tl.load(bg + kk[:, None] * sbk + rn[None, :] * sbn,
                            mask=(kk < K)[:, None] & ncols[None, :], other=0.0)
                acc += tl.dot(a, b)
            tl.store(c_ptr + rows[:, None] * N + rn[None, :], acc.to(c_ptr.dtype.element_ty),
                     mask=live[:, None] & ncols[None, :])
