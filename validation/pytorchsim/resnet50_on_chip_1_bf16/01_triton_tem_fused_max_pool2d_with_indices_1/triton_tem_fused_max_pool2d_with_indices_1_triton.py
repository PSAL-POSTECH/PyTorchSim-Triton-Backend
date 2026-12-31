
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.template(

num_stages=1,
num_warps=1,
triton_meta={'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [1802240], "memory": "scratchpad", "sizes": [2, 880, 1024], "strides": [901120, 1024, 1]}, {"role": "in", "dtype": "float32", "shape": [204288], "memory": "scratchpad", "sizes": [1, 56, 1, 57, 64], "strides": [204288, 3648, 3648, 64, 1]}, {"role": "out", "dtype": "bfloat16", "shape": [200704], "memory": "scratchpad", "sizes": [1, 56, 56, 64], "strides": [200704, 3584, 64, 1]}], "grid": [1, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'signature': {'arg_Y': '*bf16', 'arg_M': '*fp32', 'out_ptr0': '*bf16'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
inductor_meta={'kernel_name': 'triton_tem_fused_max_pool2d_with_indices_1', 'backend_hash': 'F561F6E0FB4FCB89D9E127DBC59C43854E084A12AD1F0E9CE0EE999303D961B6', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'LANES': 128, 'LINES': 8, 'LEAD': 64, 'PLANE': 880, 'PLACES': 58, 'IMAGES': 1, 'CHANNELS': 64, 'KERNEL_H': 3, 'STRIDE_H': 2, 'PADDING_H': 1, 'IN_H': 112, 'OUT_H': 56, 'OUT_W': 56, 'WINDOWS': 4, 'GROUPS': 14, 'BLOCK_G': 16, 'BLOCK_N': 1, 'BLOCK_C': 64, 'BLOCK_P': 64, 'READS': [(1, -1, True), (0, 0, False), (1, 0, True)], 'KEPT': [(1, 0, 56, [(0, 1, 1)])], 'LEFT': 1, 'WIDTH': 57}},

)
@triton.jit
def triton_tem_fused_max_pool2d_with_indices_1(arg_Y, arg_M, out_ptr0):
    LANES : tl.constexpr = 128
    LINES : tl.constexpr = 8
    LEAD : tl.constexpr = 64
    PLANE : tl.constexpr = 880
    PLACES : tl.constexpr = 58
    IMAGES : tl.constexpr = 1
    CHANNELS : tl.constexpr = 64
    KERNEL_H : tl.constexpr = 3
    STRIDE_H : tl.constexpr = 2
    PADDING_H : tl.constexpr = 1
    IN_H : tl.constexpr = 112
    OUT_H : tl.constexpr = 56
    OUT_W : tl.constexpr = 56
    WINDOWS : tl.constexpr = 4
    GROUPS : tl.constexpr = 14
    BLOCK_G : tl.constexpr = 16
    BLOCK_N : tl.constexpr = 1
    BLOCK_C : tl.constexpr = 64
    BLOCK_P : tl.constexpr = 64
    READS : tl.constexpr = [(1, -1, True), (0, 0, False), (1, 0, True)]
    KEPT : tl.constexpr = [(1, 0, 56, [(0, 1, 1)])]
    LEFT : tl.constexpr = 1
    WIDTH : tl.constexpr = 57
    INDEX_DTYPE : tl.constexpr = tl.int32
    Y = arg_Y
    M = arg_M

    g = tl.arange(0, BLOCK_G)[:, None, None, None]
    n = tl.arange(0, BLOCK_N)[None, :, None, None]
    p = tl.arange(0, BLOCK_P)[None, None, :, None]
    c = tl.arange(0, BLOCK_C)[None, None, None, :]
    of = (n < IMAGES) & (c < CHANNELS)




    x_1_0 = tl.load(
        Y + (((g + -1) * IMAGES + n) * PLACES + p + 944) * (LINES * LANES)
        + 896 + c,
        mask=(g < GROUPS) & (p < 56) & of, other=0.0).to(tl.float32)


    x_1_1 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 944) * (LINES * LANES)
        + 0 + c,
        mask=(g < GROUPS) & (p < 56) & of, other=0.0).to(tl.float32)


    x_1_2 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 944) * (LINES * LANES)
        + 128 + c,
        mask=(g < GROUPS) & (p < 56) & of, other=0.0).to(tl.float32)


    x_1_3 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 944) * (LINES * LANES)
        + 256 + c,
        mask=(g < GROUPS) & (p < 56) & of, other=0.0).to(tl.float32)


    x_1_4 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 944) * (LINES * LANES)
        + 384 + c,
        mask=(g < GROUPS) & (p < 56) & of, other=0.0).to(tl.float32)


    x_1_5 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 944) * (LINES * LANES)
        + 512 + c,
        mask=(g < GROUPS) & (p < 56) & of, other=0.0).to(tl.float32)


    x_1_6 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 944) * (LINES * LANES)
        + 640 + c,
        mask=(g < GROUPS) & (p < 56) & of, other=0.0).to(tl.float32)


    x_1_7 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 944) * (LINES * LANES)
        + 768 + c,
        mask=(g < GROUPS) & (p < 56) & of, other=0.0).to(tl.float32)


    x_1_8 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 944) * (LINES * LANES)
        + 896 + c,
        mask=(g < GROUPS) & (p < 56) & of, other=0.0).to(tl.float32)


    idx_h = g * WINDOWS + 0
    m_1_0 = M + ((0 * OUT_H + idx_h) * IMAGES + n) * (WIDTH * CHANNELS) + c
    tl.store(m_1_0 + (LEFT + p) * CHANNELS, tl.maximum(tl.maximum(x_1_0, x_1_1, tl.PropagateNan.ALL), x_1_2, tl.PropagateNan.ALL), mask=(idx_h < OUT_H) & (p < 56) & of)

    e = tl.arange(0, 1)[None, None, :, None]
    tl.store(m_1_0 + (0 + e) * CHANNELS,
             tl.zeros((BLOCK_G, BLOCK_N, 1, BLOCK_C), dtype=tl.float32),
             mask=(idx_h < OUT_H) & (e < 1) & of)


    idx_h = g * WINDOWS + 1
    m_1_1 = M + ((0 * OUT_H + idx_h) * IMAGES + n) * (WIDTH * CHANNELS) + c
    tl.store(m_1_1 + (LEFT + p) * CHANNELS, tl.maximum(tl.maximum(x_1_2, x_1_3, tl.PropagateNan.ALL), x_1_4, tl.PropagateNan.ALL), mask=(idx_h < OUT_H) & (p < 56) & of)

    e = tl.arange(0, 1)[None, None, :, None]
    tl.store(m_1_1 + (0 + e) * CHANNELS,
             tl.zeros((BLOCK_G, BLOCK_N, 1, BLOCK_C), dtype=tl.float32),
             mask=(idx_h < OUT_H) & (e < 1) & of)


    idx_h = g * WINDOWS + 2
    m_1_2 = M + ((0 * OUT_H + idx_h) * IMAGES + n) * (WIDTH * CHANNELS) + c
    tl.store(m_1_2 + (LEFT + p) * CHANNELS, tl.maximum(tl.maximum(x_1_4, x_1_5, tl.PropagateNan.ALL), x_1_6, tl.PropagateNan.ALL), mask=(idx_h < OUT_H) & (p < 56) & of)

    e = tl.arange(0, 1)[None, None, :, None]
    tl.store(m_1_2 + (0 + e) * CHANNELS,
             tl.zeros((BLOCK_G, BLOCK_N, 1, BLOCK_C), dtype=tl.float32),
             mask=(idx_h < OUT_H) & (e < 1) & of)


    idx_h = g * WINDOWS + 3
    m_1_3 = M + ((0 * OUT_H + idx_h) * IMAGES + n) * (WIDTH * CHANNELS) + c
    tl.store(m_1_3 + (LEFT + p) * CHANNELS, tl.maximum(tl.maximum(x_1_6, x_1_7, tl.PropagateNan.ALL), x_1_8, tl.PropagateNan.ALL), mask=(idx_h < OUT_H) & (p < 56) & of)

    e = tl.arange(0, 1)[None, None, :, None]
    tl.store(m_1_3 + (0 + e) * CHANNELS,
             tl.zeros((BLOCK_G, BLOCK_N, 1, BLOCK_C), dtype=tl.float32),
             mask=(idx_h < OUT_H) & (e < 1) & of)







    y_0_0 = tl.load(m_1_0 + (LEFT + -1 + p) * CHANNELS,
                      mask=(g * WINDOWS + 0 < OUT_H) & (p < OUT_W) & of, other=0.0)

    y_0_1 = tl.load(m_1_1 + (LEFT + -1 + p) * CHANNELS,
                      mask=(g * WINDOWS + 1 < OUT_H) & (p < OUT_W) & of, other=0.0)

    y_0_2 = tl.load(m_1_2 + (LEFT + -1 + p) * CHANNELS,
                      mask=(g * WINDOWS + 2 < OUT_H) & (p < OUT_W) & of, other=0.0)

    y_0_3 = tl.load(m_1_3 + (LEFT + -1 + p) * CHANNELS,
                      mask=(g * WINDOWS + 3 < OUT_H) & (p < OUT_W) & of, other=0.0)







    x_0_0 = tl.load(
        Y + (((g + -1) * IMAGES + n) * PLACES + p + 64) * (LINES * LANES)
        + 896 + c,
        mask=(g < GROUPS) & (p < OUT_W) & of, other=0.0).to(tl.float32)


    x_0_1 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 64) * (LINES * LANES)
        + 0 + c,
        mask=(g < GROUPS) & (p < OUT_W) & of, other=0.0).to(tl.float32)


    x_0_2 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 64) * (LINES * LANES)
        + 128 + c,
        mask=(g < GROUPS) & (p < OUT_W) & of, other=0.0).to(tl.float32)


    x_0_3 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 64) * (LINES * LANES)
        + 256 + c,
        mask=(g < GROUPS) & (p < OUT_W) & of, other=0.0).to(tl.float32)


    x_0_4 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 64) * (LINES * LANES)
        + 384 + c,
        mask=(g < GROUPS) & (p < OUT_W) & of, other=0.0).to(tl.float32)


    x_0_5 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 64) * (LINES * LANES)
        + 512 + c,
        mask=(g < GROUPS) & (p < OUT_W) & of, other=0.0).to(tl.float32)


    x_0_6 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 64) * (LINES * LANES)
        + 640 + c,
        mask=(g < GROUPS) & (p < OUT_W) & of, other=0.0).to(tl.float32)


    x_0_7 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 64) * (LINES * LANES)
        + 768 + c,
        mask=(g < GROUPS) & (p < OUT_W) & of, other=0.0).to(tl.float32)


    x_0_8 = tl.load(
        Y + (((g + 0) * IMAGES + n) * PLACES + p + 64) * (LINES * LANES)
        + 896 + c,
        mask=(g < GROUPS) & (p < OUT_W) & of, other=0.0).to(tl.float32)






    y_2_0 = tl.load(m_1_0 + (LEFT + 0 + p) * CHANNELS,
                      mask=(g * WINDOWS + 0 < OUT_H) & (p < OUT_W) & of, other=0.0)

    y_2_1 = tl.load(m_1_1 + (LEFT + 0 + p) * CHANNELS,
                      mask=(g * WINDOWS + 1 < OUT_H) & (p < OUT_W) & of, other=0.0)

    y_2_2 = tl.load(m_1_2 + (LEFT + 0 + p) * CHANNELS,
                      mask=(g * WINDOWS + 2 < OUT_H) & (p < OUT_W) & of, other=0.0)

    y_2_3 = tl.load(m_1_3 + (LEFT + 0 + p) * CHANNELS,
                      mask=(g * WINDOWS + 3 < OUT_H) & (p < OUT_W) & of, other=0.0)












    best = tl.maximum(tl.maximum(y_0_0, tl.maximum(tl.maximum(x_0_0, x_0_1, tl.PropagateNan.ALL), x_0_2, tl.PropagateNan.ALL), tl.PropagateNan.ALL), y_2_0, tl.PropagateNan.ALL)
    idx_h = g * WINDOWS + 0
    mask = (idx_h < OUT_H) & (p < OUT_W) & of
    xindex = c + 64*p + 3584*idx_h + 200704*n
    tl.store(out_ptr0 + (tl.broadcast_to(c + 64*p + 3584*idx_h, [BLOCK_G, BLOCK_N, BLOCK_P, BLOCK_C])), best, mask)









    best = tl.maximum(tl.maximum(y_0_1, tl.maximum(tl.maximum(x_0_2, x_0_3, tl.PropagateNan.ALL), x_0_4, tl.PropagateNan.ALL), tl.PropagateNan.ALL), y_2_1, tl.PropagateNan.ALL)
    idx_h = g * WINDOWS + 1
    mask = (idx_h < OUT_H) & (p < OUT_W) & of
    xindex = c + 64*p + 3584*idx_h + 200704*n
    tl.store(out_ptr0 + (tl.broadcast_to(c + 64*p + 3584*idx_h, [BLOCK_G, BLOCK_N, BLOCK_P, BLOCK_C])), best, mask)









    best = tl.maximum(tl.maximum(y_0_2, tl.maximum(tl.maximum(x_0_4, x_0_5, tl.PropagateNan.ALL), x_0_6, tl.PropagateNan.ALL), tl.PropagateNan.ALL), y_2_2, tl.PropagateNan.ALL)
    idx_h = g * WINDOWS + 2
    mask = (idx_h < OUT_H) & (p < OUT_W) & of
    xindex = c + 64*p + 3584*idx_h + 200704*n
    tl.store(out_ptr0 + (tl.broadcast_to(c + 64*p + 3584*idx_h, [BLOCK_G, BLOCK_N, BLOCK_P, BLOCK_C])), best, mask)









    best = tl.maximum(tl.maximum(y_0_3, tl.maximum(tl.maximum(x_0_6, x_0_7, tl.PropagateNan.ALL), x_0_8, tl.PropagateNan.ALL), tl.PropagateNan.ALL), y_2_3, tl.PropagateNan.ALL)
    idx_h = g * WINDOWS + 3
    mask = (idx_h < OUT_H) & (p < OUT_W) & of
    xindex = c + 64*p + 3584*idx_h + 200704*n
    tl.store(out_ptr0 + (tl.broadcast_to(c + 64*p + 3584*idx_h, [BLOCK_G, BLOCK_N, BLOCK_P, BLOCK_C])), best, mask)
