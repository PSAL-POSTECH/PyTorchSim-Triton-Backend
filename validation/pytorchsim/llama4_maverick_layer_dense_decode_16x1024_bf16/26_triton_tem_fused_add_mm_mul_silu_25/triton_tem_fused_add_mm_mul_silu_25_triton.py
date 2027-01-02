
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.template(

num_stages=1,
num_warps=4,
triton_meta={'signature': {'in_ptr0': '*bf16', 'arg_W': '*bf16', 'arg_B': '*bf16', 'in_ptr3': '*bf16', 'in_ptr4': '*bf16', 'in_ptr5': '*bf16', 'out_ptr1': '*bf16'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [81920], "memory": "scratchpad", "sizes": [16, 5120], "strides": [5120, 1], "assigned": true, "readers": [{"loops": [[16, 5120]], "reduced": [[5120, 1]]}, {"loops": [[16, 5120], [5120, 1]], "reduced": []}, {"loops": [[16, 5120], [5120, 1]], "reduced": []}, {"loops": [[16, 5120], [5120, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [10485760], "memory": "scratchpad", "sizes": [5120, 2048], "strides": [2048, 1], "assigned": true, "readers": [{"loops": [[5120, 2048], [2048, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [10485760], "memory": "scratchpad", "sizes": [2048, 5120], "strides": [5120, 1], "assigned": true, "readers": [{"loops": [[2048, 5120], [5120, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [32768], "memory": "scratchpad", "sizes": [16, 2048], "strides": [2048, 1], "assigned": true, "readers": [{"loops": [[16, 2048], [2048, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [16], "memory": "scratchpad", "sizes": [16, 1], "strides": [1, 16], "assigned": false, "readers": [{"loops": [[16, 1]], "reduced": []}, {"loops": [[16, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [5120], "memory": "scratchpad", "sizes": [5120], "strides": [1], "assigned": false, "readers": [{"loops": [[5120, 1]], "reduced": []}, {"loops": [[5120, 1]], "reduced": []}]}, {"role": "out", "dtype": "bfloat16", "shape": [81920], "memory": "dram", "sizes": [16, 5120], "strides": [5120, 1], "assigned": true, "readers": []}], "grid": [1, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/tmp/ptb/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
inductor_meta={'kernel_name': 'triton_tem_fused_add_mm_mul_silu_25', 'backend_hash': '183D1C3B2EC6C3B2FD121D97320D030AE2187FC807AD0F71B3607C29C9229779', 'assert_indirect_indexing': False, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'EVEN_K': False, 'USE_FAST_ACCUM': False, 'ACC_TYPE': 'tl.float32', 'BLOCK_M': 16, 'BLOCK_N': 8192, 'BLOCK_K': 1024, 'GROUP_M': 8, 'ALLOW_TF32': False, 'WINDOW_M': 16, 'WINDOW_N': 8192, 'WINDOW_K': 768, 'BLOCK_J': 8192, 'WHOLE_J': 5120}},

)
@triton.jit
def triton_tem_fused_add_mm_mul_silu_25(in_ptr0, arg_W, arg_B, in_ptr3, in_ptr4, in_ptr5, out_ptr1):
    EVEN_K : tl.constexpr = False
    USE_FAST_ACCUM : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    BLOCK_M : tl.constexpr = 16
    BLOCK_N : tl.constexpr = 8192
    BLOCK_K : tl.constexpr = 1024
    GROUP_M : tl.constexpr = 8
    ALLOW_TF32 : tl.constexpr = False
    INDEX_DTYPE : tl.constexpr = tl.int32
    WINDOW_M : tl.constexpr = 16
    WINDOW_N : tl.constexpr = 8192
    WINDOW_K : tl.constexpr = 768
    BLOCK_J : tl.constexpr = 8192
    WHOLE_J : tl.constexpr = 5120
    W = arg_W
    B = arg_B






    M = 16
    J = 5120
    K = 2048
    N = 5120

    rm = tl.program_id(0).to(INDEX_DTYPE) * WINDOW_M + tl.arange(0, BLOCK_M).to(INDEX_DTYPE)
    rj = tl.arange(0, BLOCK_J).to(INDEX_DTYPE)
    rk = tl.arange(0, BLOCK_K).to(INDEX_DTYPE)
    row = rm[:, None]
    row_mask = (row < M)


    x_mask = rj[None, :] < J

    for n_idx in range(0, tl.cdiv(N, WINDOW_N)):
        rn = n_idx * WINDOW_N + tl.arange(0, BLOCK_N).to(INDEX_DTYPE)
        x_row = (rm % M)[:, None]
        x_column = rj[None, :]
        xindex = x_column + 5120*x_row
        tmp22 = tl.load(in_ptr0 + (tl.broadcast_to(x_column + 5120*x_row, [BLOCK_M, BLOCK_J])), x_mask, eviction_policy='evict_last').to(tl.float32)
        tmp25 = tl.load(in_ptr4 + (tl.broadcast_to(x_row, [BLOCK_M, BLOCK_J])), x_mask, eviction_policy='evict_last').to(tl.float32)
        tmp33 = tl.load(in_ptr5 + (tl.broadcast_to(x_column, [BLOCK_M, BLOCK_J])), x_mask, eviction_policy='evict_last').to(tl.float32)
        tmp23 = tmp22.to(tl.bfloat16)
        tmp24 = tmp23.to(tl.float32)
        tmp26 = tmp25.to(tl.bfloat16)
        tmp27 = tmp26.to(tl.float32)
        tmp28 = tmp24 * tmp27
        tmp29 = tmp28.to(tl.bfloat16)
        tmp30 = tmp29.to(tl.float32)
        tmp31 = tmp30.to(tl.bfloat16)
        tmp32 = tmp31.to(tl.float32)
        tmp34 = tmp33.to(tl.bfloat16)
        tmp35 = tmp34.to(tl.float32)
        tmp36 = tmp32 * tmp35
        tmp37 = tmp36.to(tl.bfloat16)
        tmp38 = tmp37.to(tl.float32)
        x = tmp38.to(tl.bfloat16).broadcast_to(xindex.shape)
        xindex = rk[:, None] + rn[None, :]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=ACC_TYPE)
        for k_idx in range(0, tl.cdiv(K, WINDOW_K)):
            middle = rk[None, :] + k_idx * WINDOW_K

            k_mask = (rk < K - k_idx * WINDOW_K) & (rk < WINDOW_K)
            b_mask = k_mask[:, None]


            w_mask = (rj[:, None] < J) & k_mask[None, :]

            idx_m = rj[:, None]
            idx_n = middle
            xindex = idx_n + 2048*idx_m
            w = tl.load(W + (xindex), mask=w_mask, other=0.0)
            part = tl.dot(x, w, allow_tf32=ALLOW_TF32)
            a_mask = row_mask & k_mask[None, :]
            xindex = middle + 2048*row
            tmp0 = part.to(tl.bfloat16)
            tmp1 = tmp0.to(tl.float32)
            tmp16 = tl.load(in_ptr3 + (tl.broadcast_to(middle + 2048*row, [BLOCK_M, BLOCK_K])), a_mask, eviction_policy='evict_last').to(tl.float32)
            tmp4 = tmp1.to(tl.float32)
            tmp5 = -tmp4
            tmp6 = libdevice.exp(tmp5)
            tmp7 = tl.full([1], 1.0, tl.float32)
            tmp8 = tmp6 + tmp7
            tmp9 = (tmp4 / tmp8)
            tmp10 = tmp9.to(tl.bfloat16)
            tmp11 = tmp10.to(tl.float32)
            tmp12 = tmp11.to(tl.bfloat16)
            tmp13 = tmp12.to(tl.float32)
            tmp14 = tmp13.to(tl.bfloat16)
            tmp15 = tmp14.to(tl.float32)
            tmp17 = tmp16.to(tl.bfloat16)
            tmp18 = tmp17.to(tl.float32)
            tmp19 = tmp15 * tmp18
            tmp20 = tmp19.to(tl.bfloat16)
            tmp21 = tmp20.to(tl.float32)
            a = tl.where(a_mask, tmp21, 0.0).to(tl.bfloat16)
            idx_m = rk[:, None] + k_idx * WINDOW_K
            idx_n = (rn % N)[None, :]
            xindex = idx_n + 5120*idx_m
            b = tl.load(B + (xindex), mask=b_mask, other=0.0)
            acc += tl.dot(a, b, allow_tf32=ALLOW_TF32)

        column = rn[None, :]
        mask = row_mask & (column < N)
        xindex = column + 5120*row
        tmp2 = tl.load(in_ptr0 + (tl.broadcast_to(column + 5120*row, [BLOCK_M, BLOCK_N])), mask, eviction_policy='evict_last').to(tl.float32)
        tmp3 = acc + tmp2
        tl.store(out_ptr1 + (tl.broadcast_to(xindex, [BLOCK_M, BLOCK_N])), tmp3, mask)
