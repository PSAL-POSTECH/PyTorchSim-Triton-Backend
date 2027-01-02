
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.template(

num_stages=1,
num_warps=4,
triton_meta={'signature': {'arg_B': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'out_ptr1': '*bf16'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [671088640], "memory": "dram", "sizes": [16, 8192, 5120], "strides": [41943040, 5120, 1], "readers": [{"loops": [[16, 41943040], [8192, 5120], [5120, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [2097152], "memory": "scratchpad", "sizes": [16, 16, 8192], "strides": [131072, 8192, 1], "assigned": true, "readers": [{"loops": [[16, 131072], [16, 8192], [8192, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [2097152], "memory": "scratchpad", "sizes": [16, 16, 8192], "strides": [131072, 8192, 1], "assigned": true, "readers": [{"loops": [[16, 131072], [16, 8192], [8192, 1]], "reduced": []}]}, {"role": "out", "dtype": "bfloat16", "shape": [81920], "memory": "scratchpad", "sizes": [16, 5120], "strides": [5120, 1], "assigned": true, "readers": [{"loops": [[16, 5120], [5120, 1]], "reduced": []}]}], "grid": [4, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/tmp/ptb/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
inductor_meta={'kernel_name': 'triton_tem_fused_bmm_mul_silu_sum_23', 'backend_hash': '183D1C3B2EC6C3B2FD121D97320D030AE2187FC807AD0F71B3607C29C9229779', 'assert_indirect_indexing': False, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'EVEN_K': True, 'USE_FAST_ACCUM': False, 'ACC_TYPE': 'tl.float32', 'BLOCK_M': 16, 'BLOCK_N': 2048, 'BLOCK_K': 512, 'GROUP_M': 8, 'BLOCK_Q': 8, 'ALLOW_TF32': False, 'PADDED': ['n'], 'CUT': [], 'WINDOW_M': 16, 'WINDOW_N': 1280, 'WINDOW_K': 512, 'WINDOW_Q': 8}},

)
@triton.jit
def triton_tem_fused_bmm_mul_silu_sum_23(arg_B, in_ptr1, in_ptr2, out_ptr1):
    EVEN_K : tl.constexpr = True
    USE_FAST_ACCUM : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    BLOCK_M : tl.constexpr = 16
    BLOCK_N : tl.constexpr = 2048
    BLOCK_K : tl.constexpr = 512
    GROUP_M : tl.constexpr = 8
    BLOCK_Q : tl.constexpr = 8
    ALLOW_TF32 : tl.constexpr = False
    INDEX_DTYPE : tl.constexpr = tl.int32
    WINDOW_M : tl.constexpr = 16
    WINDOW_N : tl.constexpr = 1280
    WINDOW_K : tl.constexpr = 512
    WINDOW_Q : tl.constexpr = 8
    B = arg_B






    M = 16
    N = 5120
    K = 8192
    BATCH = 16

    grid_n = tl.cdiv(N, WINDOW_N)
    pid = tl.program_id(0).to(INDEX_DTYPE)
    im, jn, ik = tl.arange(0, BLOCK_M), tl.arange(0, BLOCK_N), tl.arange(0, BLOCK_K)
    rm = pid // grid_n * WINDOW_M + im.to(INDEX_DTYPE)
    rn = pid % grid_n * WINDOW_N + jn.to(INDEX_DTYPE)
    rk = ik.to(INDEX_DTYPE)
    row, column = rm[None, :, None], rn[None, None, :]
    row_mask = (row < M)
    column_mask = (jn < WINDOW_N)[None, None, :]

    iq = tl.arange(0, BLOCK_Q)

    total0 = tl.full((1, BLOCK_M, BLOCK_N), 0, tl.float32)
    for q_idx in range(0, tl.cdiv(BATCH, WINDOW_Q)):

        idx_q = (q_idx * WINDOW_Q + iq.to(INDEX_DTYPE))[:, None, None]
        matrix_mask = (idx_q < BATCH)

        acc = tl.zeros((BLOCK_Q, BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
        for k_idx in range(0, tl.cdiv(K, WINDOW_K)):




            idx_m = row
            idx_n = rk[None, None, :] + k_idx * WINDOW_K
            xindex = idx_n + 8192*idx_m + 131072*idx_q
            tmp2 = tl.load(in_ptr1 + (tl.broadcast_to(idx_n + 8192*idx_m + 131072*idx_q, [BLOCK_Q, BLOCK_M, BLOCK_K])), None, eviction_policy='evict_last').to(tl.float32)
            tmp15 = tl.load(in_ptr2 + (tl.broadcast_to(idx_n + 8192*idx_m + 131072*idx_q, [BLOCK_Q, BLOCK_M, BLOCK_K])), None, eviction_policy='evict_last').to(tl.float32)
            tmp3 = tmp2.to(tl.float32)
            tmp4 = -tmp3
            tmp5 = libdevice.exp(tmp4)
            tmp6 = tl.full([1], 1.0, tl.float32)
            tmp7 = tmp5 + tmp6
            tmp8 = (tmp3 / tmp7)
            tmp9 = tmp8.to(tl.bfloat16)
            tmp10 = tmp9.to(tl.float32)
            tmp11 = tmp10.to(tl.bfloat16)
            tmp12 = tmp11.to(tl.float32)
            tmp13 = tmp12.to(tl.bfloat16)
            tmp14 = tmp13.to(tl.float32)
            tmp16 = tmp15.to(tl.bfloat16)
            tmp17 = tmp16.to(tl.float32)
            tmp18 = tmp14 * tmp17
            tmp19 = tmp18.to(tl.bfloat16)
            tmp20 = tmp19.to(tl.float32)
            a = tmp20.to(tl.bfloat16).broadcast_to(xindex.shape)
            idx_m = rk[None, :, None] + k_idx * WINDOW_K
            idx_n = column
            xindex = idx_n + 5120*idx_m + 41943040*idx_q
            b = tl.load(B + (xindex), mask=column_mask, other=0.0)
            acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)

        mask = row_mask & column_mask & matrix_mask
        xindex = column + 5120*row + 81920*idx_q
        tmp0 = acc.to(tl.bfloat16)
        tmp1 = tmp0.to(tl.float32)
        total0 = total0 + tl.sum(tl.where(mask, tmp1, 0), 0)[None]
    tl.store(out_ptr1 + (column + 5120*row), total0, row_mask & column_mask)
