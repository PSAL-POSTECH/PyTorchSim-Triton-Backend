
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.template(

num_stages=1,
num_warps=4,
triton_meta={'signature': {'arg_B': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'out_ptr0': '*bf16'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [671088640], "memory": "dram", "sizes": [16, 5120, 8192], "strides": [41943040, 8192, 1], "readers": [{"loops": [[16, 41943040], [5120, 8192], [8192, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [655360], "memory": "scratchpad", "sizes": [128, 5120], "strides": [5120, 1], "assigned": true, "readers": [{"loops": [[128, 5120], [5120, 1]], "reduced": []}, {"loops": [[128, 5120], [5120, 1]], "reduced": []}, {"loops": [[128, 5120], [5120, 1]], "reduced": []}, {"loops": [[128, 5120], [5120, 1]], "reduced": []}, {"loops": [[128, 5120], [5120, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [2048], "memory": "scratchpad", "sizes": [16, 128], "strides": [128, 1], "assigned": true, "readers": [{"loops": [[16, 128], [128, 1]], "reduced": []}, {"loops": [[16, 128], [128, 1]], "reduced": []}]}, {"role": "out", "dtype": "bfloat16", "shape": [16777216], "memory": "scratchpad", "sizes": [16, 128, 8192], "strides": [1048576, 8192, 1], "assigned": true, "readers": [{"loops": [[16, 1048576], [128, 8192], [8192, 1]], "reduced": []}]}], "grid": [1, 8, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/tmp/ptb/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
inductor_meta={'kernel_name': 'triton_tem_fused_bmm_mul_unsqueeze_19', 'backend_hash': '183D1C3B2EC6C3B2FD121D97320D030AE2187FC807AD0F71B3607C29C9229779', 'assert_indirect_indexing': False, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'EVEN_K': False, 'USE_FAST_ACCUM': False, 'ACC_TYPE': 'tl.float32', 'BLOCK_M': 128, 'BLOCK_N': 512, 'BLOCK_K': 8192, 'GROUP_M': 8, 'BLOCK_Q': 2, 'ALLOW_TF32': False, 'PADDED': ['n'], 'CUT': ['n', 'k'], 'WINDOW_M': 128, 'WINDOW_N': 384, 'WINDOW_K': 8192, 'WINDOW_Q': 2}},

)
@triton.jit
def triton_tem_fused_bmm_mul_unsqueeze_19(arg_B, in_ptr1, in_ptr2, out_ptr0):
    EVEN_K : tl.constexpr = False
    USE_FAST_ACCUM : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    BLOCK_M : tl.constexpr = 128
    BLOCK_N : tl.constexpr = 512
    BLOCK_K : tl.constexpr = 8192
    GROUP_M : tl.constexpr = 8
    BLOCK_Q : tl.constexpr = 2
    ALLOW_TF32 : tl.constexpr = False
    INDEX_DTYPE : tl.constexpr = tl.int32
    WINDOW_M : tl.constexpr = 128
    WINDOW_N : tl.constexpr = 384
    WINDOW_K : tl.constexpr = 8192
    WINDOW_Q : tl.constexpr = 2
    B = arg_B









    M = 128
    N = 8192
    K = 5120

    im, jn, ik = tl.arange(0, BLOCK_M), tl.arange(0, BLOCK_N), tl.arange(0, BLOCK_K)

    rm = tl.program_id(0).to(INDEX_DTYPE) * WINDOW_M + im.to(INDEX_DTYPE)
    rk = ik.to(INDEX_DTYPE)
    row = rm[None, :, None]

    row_mask = (row < M)

    BATCH = 16
    iq = tl.arange(0, BLOCK_Q)
    idx_q = (tl.program_id(1).to(INDEX_DTYPE) * WINDOW_Q + iq.to(INDEX_DTYPE))[:, None, None]
    matrix_mask = (idx_q < BATCH)

    for n_idx in range(0, tl.cdiv(N, WINDOW_N)):
        rn = n_idx * WINDOW_N + jn.to(INDEX_DTYPE)
        column = rn[None, None, :]
        column_mask = (jn < WINDOW_N)[None, None, :] & (column < N)
        acc = tl.zeros((BLOCK_Q, BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
        for k_idx in range(0, tl.cdiv(K, WINDOW_K)):

            k_mask = (rk < K - k_idx * WINDOW_K)




            idx_m = row
            idx_n = rk[None, None, :] + k_idx * WINDOW_K
            xindex = idx_n + 5120*idx_m + 655360*idx_q
            tmp0 = tl.load(in_ptr1 + (tl.broadcast_to(idx_n + 5120*idx_m, [BLOCK_Q, BLOCK_M, BLOCK_K])), k_mask[None, None, :], eviction_policy='evict_last').to(tl.float32)
            tmp3 = tl.load(in_ptr2 + (tl.broadcast_to(idx_m + 128*idx_q, [BLOCK_Q, BLOCK_M, BLOCK_K])), k_mask[None, None, :], eviction_policy='evict_last').to(tl.float32)
            tmp1 = tmp0.to(tl.bfloat16)
            tmp2 = tmp1.to(tl.float32)
            tmp4 = tmp3.to(tl.bfloat16)
            tmp5 = tmp4.to(tl.float32)
            tmp6 = tmp2 * tmp5
            tmp7 = tmp6.to(tl.bfloat16)
            tmp8 = tmp7.to(tl.float32)
            a = tmp8.to(tl.bfloat16).broadcast_to(xindex.shape)
            idx_m = rk[None, :, None] + k_idx * WINDOW_K
            idx_n = column
            xindex = idx_n + 8192*idx_m + 41943040*idx_q
            b = tl.load(B + (xindex), mask=k_mask[None, :, None] & column_mask, other=0.0)
            acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)

        mask = row_mask & column_mask & matrix_mask
        xindex = column + 8192*row + 1048576*idx_q
        tl.store(out_ptr0 + (tl.broadcast_to(xindex, [BLOCK_Q, BLOCK_M, BLOCK_N])), acc, mask)
