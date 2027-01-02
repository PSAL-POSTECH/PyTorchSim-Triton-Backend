
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.template(

num_stages=1,
num_warps=1,
triton_meta={'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [1664000], "memory": "scratchpad", "sizes": [13000, 128], "strides": [128, 1]}, {"role": "in", "dtype": "bfloat16", "shape": [524288], "memory": "scratchpad", "sizes": [512, 1024], "strides": [1024, 1]}, {"role": "in", "dtype": "bfloat16", "shape": [64], "memory": "scratchpad", "sizes": [64], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [64], "memory": "scratchpad", "sizes": [64], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [64], "memory": "scratchpad", "sizes": [64], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [64], "memory": "scratchpad", "sizes": [64], "strides": [1]}, {"role": "out", "dtype": "bfloat16", "shape": [14254080], "memory": "scratchpad", "sizes": [2, 6960, 1024], "strides": [7127040, 1024, 1]}], "grid": [1, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'signature': {'arg_T': '*bf16', 'arg_W': '*bf16', 'arg_GAMMA': '*bf16', 'arg_BETA': '*bf16', 'arg_MEAN': '*bf16', 'arg_VAR': '*bf16', 'out_ptr0': '*bf16'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
inductor_meta={'kernel_name': 'triton_tem_fused_0', 'backend_hash': '7B807BE7ACF0A972D5DA06C50DFA944B83ED97BF4BAFC58EB26DDED6A4DF6788', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'LANES': 128, 'LINES': 8, 'PLANES': 2, 'ROWS': 6496, 'LEAD': 464, 'CHANNELS': 64, 'EPS': 1e-05, 'BLOCK_M': 8192, 'BLOCK_LEAD': 512, 'FIRST_ROWS': [[0, 6496, 8, 6504], [6496, 8, 6504, 16]]}},

)
@triton.jit
def triton_tem_fused_0(arg_T, arg_W, arg_GAMMA, arg_BETA, arg_MEAN, arg_VAR, out_ptr0):
    LANES : tl.constexpr = 128
    LINES : tl.constexpr = 8
    PLANES : tl.constexpr = 2
    ROWS : tl.constexpr = 6496
    LEAD : tl.constexpr = 464
    CHANNELS : tl.constexpr = 64
    EPS : tl.constexpr = 1e-05
    BLOCK_M : tl.constexpr = 8192
    BLOCK_LEAD : tl.constexpr = 512
    FIRST_ROWS : tl.constexpr = [[0, 6496, 8, 6504], [6496, 8, 6504, 16]]
    INDEX_DTYPE : tl.constexpr = tl.int32
    T = arg_T
    W = arg_W
    GAMMA = arg_GAMMA
    BETA = arg_BETA
    MEAN = arg_MEAN
    VAR = arg_VAR

    m = tl.arange(0, BLOCK_M)
    k = tl.arange(0, LANES)
    line = tl.arange(0, LINES)
    col = tl.arange(0, LINES * LANES)
    known = k < CHANNELS


    t_0 = tl.load(T + (0 + m[:, None]) * LANES + k[None, :], mask=(m < ROWS)[:, None], other=0.0)
    w_0 = tl.load(W + (0 * LANES + k[:, None]) * (LINES * LANES) + col[None, :])

    t_1 = tl.load(T + (6496 + m[:, None]) * LANES + k[None, :], mask=(m < ROWS)[:, None], other=0.0)
    w_1 = tl.load(W + (1 * LANES + k[:, None]) * (LINES * LANES) + col[None, :])

    t_2 = tl.load(T + (8 + m[:, None]) * LANES + k[None, :], mask=(m < ROWS)[:, None], other=0.0)
    w_2 = tl.load(W + (2 * LANES + k[:, None]) * (LINES * LANES) + col[None, :])

    t_3 = tl.load(T + (6504 + m[:, None]) * LANES + k[None, :], mask=(m < ROWS)[:, None], other=0.0)
    w_3 = tl.load(W + (3 * LANES + k[:, None]) * (LINES * LANES) + col[None, :])

    acc = tl.zeros((BLOCK_M, LINES * LANES), dtype=tl.float32)

    acc = tl.dot(t_0, w_0, acc)

    acc = tl.dot(t_1, w_1, acc)

    acc = tl.dot(t_2, w_2, acc)

    acc = tl.dot(t_3, w_3, acc)

    scale = tl.load(GAMMA + k, mask=known, other=0.0).to(tl.float32) * tl.math.rsqrt(
        tl.load(VAR + k, mask=known, other=0.0).to(tl.float32) + EPS)
    shift = tl.load(BETA + k, mask=known, other=0.0).to(tl.float32) - tl.load(
        MEAN + k, mask=known, other=0.0).to(tl.float32) * scale
    y = tl.maximum(acc.reshape(BLOCK_M, LINES, LANES) * scale[None, None, :] + shift[None, None, :], 0.0,
                   tl.PropagateNan.ALL)
    idx_f = 0
    idx_m = LEAD + m[:, None, None]
    idx_c = line[None, :, None] * LANES + k[None, None, :]
    mask = (m < ROWS)[:, None, None]
    xindex = idx_c + 1024*idx_m + 7127040*idx_f
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, [BLOCK_M, LINES, LANES])), y, mask)

    idx_m = tl.arange(0, BLOCK_LEAD)[:, None]
    idx_c = col[None, :]
    mask = idx_m < LEAD
    y = tl.zeros((BLOCK_LEAD, LINES * LANES), dtype=tl.float32)
    xindex = idx_c + 1024*idx_m + 7127040*idx_f
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, [BLOCK_LEAD, LINES * LANES])), y, mask)



    t_0 = tl.load(T + (6496 + m[:, None]) * LANES + k[None, :], mask=(m < ROWS)[:, None], other=0.0)
    w_0 = tl.load(W + (0 * LANES + k[:, None]) * (LINES * LANES) + col[None, :])

    t_1 = tl.load(T + (8 + m[:, None]) * LANES + k[None, :], mask=(m < ROWS)[:, None], other=0.0)
    w_1 = tl.load(W + (1 * LANES + k[:, None]) * (LINES * LANES) + col[None, :])

    t_2 = tl.load(T + (6504 + m[:, None]) * LANES + k[None, :], mask=(m < ROWS)[:, None], other=0.0)
    w_2 = tl.load(W + (2 * LANES + k[:, None]) * (LINES * LANES) + col[None, :])

    t_3 = tl.load(T + (16 + m[:, None]) * LANES + k[None, :], mask=(m < ROWS)[:, None], other=0.0)
    w_3 = tl.load(W + (3 * LANES + k[:, None]) * (LINES * LANES) + col[None, :])

    acc = tl.zeros((BLOCK_M, LINES * LANES), dtype=tl.float32)

    acc = tl.dot(t_0, w_0, acc)

    acc = tl.dot(t_1, w_1, acc)

    acc = tl.dot(t_2, w_2, acc)

    acc = tl.dot(t_3, w_3, acc)

    scale = tl.load(GAMMA + k, mask=known, other=0.0).to(tl.float32) * tl.math.rsqrt(
        tl.load(VAR + k, mask=known, other=0.0).to(tl.float32) + EPS)
    shift = tl.load(BETA + k, mask=known, other=0.0).to(tl.float32) - tl.load(
        MEAN + k, mask=known, other=0.0).to(tl.float32) * scale
    y = tl.maximum(acc.reshape(BLOCK_M, LINES, LANES) * scale[None, None, :] + shift[None, None, :], 0.0,
                   tl.PropagateNan.ALL)
    idx_f = 1
    idx_m = LEAD + m[:, None, None]
    idx_c = line[None, :, None] * LANES + k[None, None, :]
    mask = (m < ROWS)[:, None, None]
    xindex = idx_c + 1024*idx_m + 7127040*idx_f
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, [BLOCK_M, LINES, LANES])), y, mask)

    idx_m = tl.arange(0, BLOCK_LEAD)[:, None]
    idx_c = col[None, :]
    mask = idx_m < LEAD
    y = tl.zeros((BLOCK_LEAD, LINES * LANES), dtype=tl.float32)
    xindex = idx_c + 1024*idx_m + 7127040*idx_f
    tl.store(out_ptr0 + (tl.broadcast_to(xindex, [BLOCK_LEAD, LINES * LANES])), y, mask)
