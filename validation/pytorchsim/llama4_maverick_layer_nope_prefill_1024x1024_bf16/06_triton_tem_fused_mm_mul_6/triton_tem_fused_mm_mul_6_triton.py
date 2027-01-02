
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.template(

num_stages=1,
num_warps=4,
triton_meta={'signature': {'arg_B': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'out_ptr0': '*bf16'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}], 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [3276800], "memory": "scratchpad", "sizes": [5120, 640], "strides": [640, 1], "assigned": true, "readers": [{"loops": [[5120, 640], [640, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [5242880], "memory": "scratchpad", "sizes": [1024, 5120], "strides": [5120, 1], "assigned": true, "readers": [{"loops": [[1024, 5120]], "reduced": [[5120, 1]]}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "scratchpad", "sizes": [1024, 1], "strides": [1, 1024], "assigned": false, "readers": [{"loops": [[1024, 1]], "reduced": []}, {"loops": [[1024, 1]], "reduced": []}, {"loops": [[1024, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [5120], "memory": "scratchpad", "sizes": [5120], "strides": [1], "assigned": false, "readers": [{"loops": [[5120, 1]], "reduced": []}, {"loops": [[5120, 1]], "reduced": []}, {"loops": [[5120, 1]], "reduced": []}]}, {"role": "out", "dtype": "bfloat16", "shape": [655360], "memory": "scratchpad", "sizes": [640, 1024], "strides": [1, 640], "assigned": true, "readers": [{"loops": [[1024, 640], [5, 128], [128, 1]], "reduced": []}, {"loops": [], "reduced": [], "lanes": 1}]}], "grid": [1, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/tmp/ptb/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}},
inductor_meta={'kernel_name': 'triton_tem_fused_mm_mul_6', 'backend_hash': '183D1C3B2EC6C3B2FD121D97320D030AE2187FC807AD0F71B3607C29C9229779', 'assert_indirect_indexing': False, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'EVEN_K': False, 'USE_FAST_ACCUM': False, 'ACC_TYPE': 'tl.float32', 'BLOCK_M': 512, 'BLOCK_N': 1024, 'BLOCK_K': 8192, 'GROUP_M': 8, 'ALLOW_TF32': False, 'WINDOW_M': 512, 'WINDOW_N': 1024, 'WINDOW_K': 8192, 'WINDOW_Q': 1}},

)
@triton.jit
def triton_tem_fused_mm_mul_6(arg_B, in_ptr1, in_ptr2, in_ptr3, out_ptr0):
    EVEN_K : tl.constexpr = False
    USE_FAST_ACCUM : tl.constexpr = False
    ACC_TYPE : tl.constexpr = tl.float32
    BLOCK_M : tl.constexpr = 512
    BLOCK_N : tl.constexpr = 1024
    BLOCK_K : tl.constexpr = 8192
    GROUP_M : tl.constexpr = 8
    ALLOW_TF32 : tl.constexpr = False
    INDEX_DTYPE : tl.constexpr = tl.int32
    WINDOW_M : tl.constexpr = 512
    WINDOW_N : tl.constexpr = 1024
    WINDOW_K : tl.constexpr = 8192
    WINDOW_Q : tl.constexpr = 1
    B = arg_B

    M = 1024
    N = 640
    K = 5120

    im, jn = tl.arange(0, BLOCK_M).to(INDEX_DTYPE), tl.arange(0, BLOCK_N).to(INDEX_DTYPE)
    rk = tl.arange(0, BLOCK_K).to(INDEX_DTYPE)
    rn = tl.program_id(0).to(INDEX_DTYPE) * WINDOW_N + jn
    n_mask, k_mask = (jn < WINDOW_N) & (rn < N), rk < K
    b_mask = k_mask[:, None] & n_mask[None, :]
    b_row, b_column = rk[:, None], rn[None, :]
    xindex = b_column + 640*b_row
    b = tl.load(B + (xindex), mask=b_mask, other=0.0)
    xindex = im[:, None] + jn[None, :]

    for m_idx in range(0, tl.cdiv(M, WINDOW_M)):
        rm = m_idx * WINDOW_M + im
        m_mask = (im < WINDOW_M) & (rm < M)
        a_mask = m_mask[:, None] & k_mask[None, :]
        a_row, a_column = rm[:, None], rk[None, :]
        xindex = a_column + 5120*a_row
        tmp0 = tl.load(in_ptr1 + (tl.broadcast_to(a_column + 5120*a_row, [BLOCK_M, BLOCK_K])), a_mask, eviction_policy='evict_last').to(tl.float32)
        tmp3 = tl.load(in_ptr2 + (tl.broadcast_to(a_row, [BLOCK_M, BLOCK_K])), a_mask, eviction_policy='evict_last').to(tl.float32)
        tmp11 = tl.load(in_ptr3 + (tl.broadcast_to(a_column, [BLOCK_M, BLOCK_K])), a_mask, eviction_policy='evict_last').to(tl.float32)
        tmp1 = tmp0.to(tl.bfloat16)
        tmp2 = tmp1.to(tl.float32)
        tmp4 = tmp3.to(tl.bfloat16)
        tmp5 = tmp4.to(tl.float32)
        tmp6 = tmp2 * tmp5
        tmp7 = tmp6.to(tl.bfloat16)
        tmp8 = tmp7.to(tl.float32)
        tmp9 = tmp8.to(tl.bfloat16)
        tmp10 = tmp9.to(tl.float32)
        tmp12 = tmp11.to(tl.bfloat16)
        tmp13 = tmp12.to(tl.float32)
        tmp14 = tmp10 * tmp13
        tmp15 = tmp14.to(tl.bfloat16)
        tmp16 = tmp15.to(tl.float32)
        a = tmp16.to(tl.bfloat16).broadcast_to(xindex.shape)

        acc = tl.dot(a, b, allow_tf32=ALLOW_TF32, out_dtype=ACC_TYPE)

        idx_m = rm[:, None]
        idx_n = rn[None, :]
        mask = m_mask[:, None] & n_mask[None, :]
        xindex = idx_n + 640*idx_m
        tl.store(out_ptr0 + (tl.broadcast_to(xindex, [BLOCK_M, BLOCK_N])), acc, mask)
