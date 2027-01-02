
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.template(

num_stages=1,
num_warps=4,
triton_meta={'signature': {'arg_A': '*bf16', 'arg_B': '*bf16', 'in_ptr2': '*bf16', 'out_ptr1': '*bf16', 'out_ptr2': '*fp32'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [655360], "memory": "dram", "sizes": [1, 1024, 5, 128], "strides": [655360, 640, 128, 1], "readers": [{"loops": [[1024, 640], [640, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [3276800], "memory": "scratchpad", "sizes": [640, 5120], "strides": [5120, 1], "assigned": true, "readers": [{"loops": [[640, 5120], [5120, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [5242880], "memory": "scratchpad", "sizes": [1024, 5120], "strides": [5120, 1], "assigned": true, "readers": [{"loops": [[1024, 5120]], "reduced": [[5120, 1]]}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}]}, {"role": "out", "dtype": "bfloat16", "shape": [5242880], "memory": "scratchpad", "sizes": [1024, 5120], "strides": [5120, 1], "assigned": true, "readers": [{"loops": [[1024, 5120]], "reduced": [[5120, 1]]}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}]}, {"role": "out", "dtype": "float32", "shape": [1024], "memory": "scratchpad", "sizes": [1024, 1], "strides": [1, 1024], "assigned": false, "readers": [{"loops": [[1024, 1]], "reduced": []}]}], "grid": [1, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/tmp/ptb/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
inductor_meta={'kernel_name': 'triton_tem_fused__to_copy_add_mean_mm_permute_pow_view_19', 'backend_hash': '183D1C3B2EC6C3B2FD121D97320D030AE2187FC807AD0F71B3607C29C9229779', 'assert_indirect_indexing': False, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'EVEN_K': False, 'USE_FAST_ACCUM': False, 'ACC_TYPE': 'tl.float32', 'BLOCK_M': 1024, 'BLOCK_N': 4096, 'BLOCK_K': 1024, 'GROUP_M': 8, 'ALLOW_TF32': False, 'PADDED': ['n'], 'CUT': ['k'], 'WINDOW_M': 1024, 'WINDOW_N': 2560, 'WINDOW_K': 1024, 'WINDOW_Q': 1}},

)
@triton.jit
def triton_tem_fused__to_copy_add_mean_mm_permute_pow_view_19(arg_A, arg_B, in_ptr2, out_ptr1, out_ptr2):
    EVEN_K : tl.constexpr = False
    USE_FAST_ACCUM : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    BLOCK_M : tl.constexpr = 1024
    BLOCK_N : tl.constexpr = 4096
    BLOCK_K : tl.constexpr = 1024
    GROUP_M : tl.constexpr = 8
    ALLOW_TF32 : tl.constexpr = False
    INDEX_DTYPE : tl.constexpr = tl.int32
    WINDOW_M : tl.constexpr = 1024
    WINDOW_N : tl.constexpr = 2560
    WINDOW_K : tl.constexpr = 1024
    WINDOW_Q : tl.constexpr = 1
    A = arg_A
    B = arg_B









    M = 1024
    N = 5120
    K = 640

    im, jn, ik = tl.arange(0, BLOCK_M), tl.arange(0, BLOCK_N), tl.arange(0, BLOCK_K)

    rm = tl.program_id(0).to(INDEX_DTYPE) * WINDOW_M + im.to(INDEX_DTYPE)
    rk = ik.to(INDEX_DTYPE)
    row = rm[:, None]

    row_mask = (row < M)

    total0 = tl.full((BLOCK_M, 1), 0, tl.float32)
    for n_idx in range(0, tl.cdiv(N, WINDOW_N)):
        rn = n_idx * WINDOW_N + jn.to(INDEX_DTYPE)
        column = rn[None, :]
        column_mask = (jn < WINDOW_N)[None, :]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
        for k_idx in range(0, tl.cdiv(K, WINDOW_K)):

            k_mask = (rk < K - k_idx * WINDOW_K)




            idx_m = row
            idx_n = rk[None, :] + k_idx * WINDOW_K
            xindex = idx_n + 640*idx_m
            a = tl.load(A + (xindex), mask=k_mask[None, :], other=0.0)
            idx_m = rk[:, None] + k_idx * WINDOW_K
            idx_n = column
            xindex = idx_n + 5120*idx_m
            b = tl.load(B + (xindex), mask=k_mask[:, None] & column_mask, other=0.0)
            acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)

        mask = row_mask & column_mask
        xindex = column + 5120*row
        tmp0 = acc.to(tl.bfloat16)
        tmp1 = tmp0.to(tl.float32)
        tmp4 = tl.load(in_ptr2 + (tl.broadcast_to(column + 5120*row, [BLOCK_M, BLOCK_N])), mask, eviction_policy='evict_last').to(tl.float32)
        tmp2 = tmp1.to(tl.bfloat16)
        tmp3 = tmp2.to(tl.float32)
        tmp5 = tmp4.to(tl.bfloat16)
        tmp6 = tmp5.to(tl.float32)
        tmp7 = tmp3 + tmp6
        tmp8 = tmp7.to(tl.bfloat16)
        tmp9 = tmp8.to(tl.float32)
        tmp10 = tmp9.to(tl.bfloat16)
        tmp11 = tmp10.to(tl.float32)
        tmp12 = tmp11.to(tl.float32)
        tmp13 = tmp12 * tmp12
        total0 = total0 + tl.sum(tl.where(mask, tmp13, 0), 1)[:, None]
        tl.store(out_ptr1 + (tl.broadcast_to(column + 5120*row, [BLOCK_M, BLOCK_N])), tmp9, mask)
    tl.store(out_ptr2 + (row), total0, (row < 1024))
