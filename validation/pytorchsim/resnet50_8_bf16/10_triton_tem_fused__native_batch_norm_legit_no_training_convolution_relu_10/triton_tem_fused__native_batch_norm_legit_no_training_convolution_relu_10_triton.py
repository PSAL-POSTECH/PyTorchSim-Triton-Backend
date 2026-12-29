
from triton.experimental.gluon.language import BlockedLayout
from triton.language.extra.pytorchsim import layout_constraint

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.template(

num_stages=1,
num_warps=4,
triton_meta={'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [3211264], "memory": "dram", "sizes": [8, 128, 56, 56], "strides": [401408, 1, 7168, 128]}, {"role": "in", "dtype": "bfloat16", "shape": [147456], "memory": "dram", "sizes": [128, 128, 3, 3], "strides": [1152, 1, 384, 128]}, {"role": "in", "dtype": "bfloat16", "shape": [128], "memory": "dram", "sizes": [128], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [128], "memory": "dram", "sizes": [128], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [128], "memory": "dram", "sizes": [128], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [128], "memory": "dram", "sizes": [128], "strides": [1]}, {"role": "out", "dtype": "bfloat16", "shape": [802816], "memory": "dram", "sizes": [8, 128, 28, 28], "strides": [100352, 1, 3584, 128]}], "grid": [8, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'signature': {'arg_X': '*bf16', 'arg_W': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'in_ptr4': '*bf16', 'in_ptr5': '*bf16', 'out_ptr1': '*bf16'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_10', 'backend_hash': '27097FCD86E4C8E2CF73E52FC7C18D75AD035859D389322D34D0E39D1B402EB2', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'KERNEL_H': 3, 'KERNEL_W': 3, 'STRIDE_H': 2, 'STRIDE_W': 2, 'PADDING_H': 1, 'PADDING_W': 1, 'ALLOW_TF32': False, 'BLOCK_H': 32, 'BLOCK_W': 32, 'BLOCK_M': 1024, 'BLOCK_N': 128, 'SLOT': 128, 'ROWS': 1, 'LAST_ROWS': 1, 'TAPS': 4, 'INNER_FROM': 0, 'INNER_TO': 28, 'BORDER': 0, 'BORDER_BLOCK': 0, 'IN_CHANNELS': 128, 'IN_WIDTH': 56, 'LANES': 128}},

)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_relu_10(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1):
    KERNEL_H : tl.constexpr = 3
    KERNEL_W : tl.constexpr = 3
    STRIDE_H : tl.constexpr = 2
    STRIDE_W : tl.constexpr = 2
    PADDING_H : tl.constexpr = 1
    PADDING_W : tl.constexpr = 1
    ALLOW_TF32 : tl.constexpr = False
    BLOCK_H : tl.constexpr = 32
    BLOCK_W : tl.constexpr = 32
    BLOCK_M : tl.constexpr = 1024
    BLOCK_N : tl.constexpr = 128
    SLOT : tl.constexpr = 128
    ROWS : tl.constexpr = 1
    LAST_ROWS : tl.constexpr = 1
    TAPS : tl.constexpr = 4
    INNER_FROM : tl.constexpr = 0
    INNER_TO : tl.constexpr = 28
    BORDER : tl.constexpr = 0
    BORDER_BLOCK : tl.constexpr = 0
    IN_CHANNELS : tl.constexpr = 128
    IN_WIDTH : tl.constexpr = 56
    LANES : tl.constexpr = 128
    INDEX_DTYPE : tl.constexpr = tl.int32
    X = arg_X
    W = arg_W

    OUT_H = 28
    OUT_W = 28
    OUT_C = 128
    IN_H = 56
    stride_xn = 401408
    stride_xh = 7168
    stride_xw = 128
    stride_wc_out = 1152
    stride_wh = 384

    tiles_h = tl.cdiv(OUT_H, BLOCK_H)
    tile = tl.program_id(0).to(INDEX_DTYPE)
    idx_n = tile // tiles_h
    oh = (tile % tiles_h) * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = tl.arange(0, BLOCK_W)
    oc = tl.program_id(1).to(INDEX_DTYPE) * BLOCK_N + tl.arange(0, BLOCK_N)
    at = tl.arange(0, SLOT)
    ih = oh * STRIDE_H - PADDING_H
    iw = ow * STRIDE_W - PADDING_W
    x_base = X + idx_n * stride_xn



    x_0 = tl.load(
        x_base + (ih + 0)[:, None, None] * stride_xh + (iw + 0)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 0 >= 0) & (ih + 0 < IN_H))[:, None, None]
        & ((iw + 0 >= 0) & (iw + 0 < 56))[None, :, None],
        other=0.0).reshape(BLOCK_M, SLOT)

    x_1 = tl.load(
        x_base + (ih + 0)[:, None, None] * stride_xh + (iw + 1)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 0 >= 0) & (ih + 0 < IN_H))[:, None, None]
        & ((iw + 1 >= 0) & (iw + 1 < 56))[None, :, None],
        other=0.0).reshape(BLOCK_M, SLOT)

    x_2 = tl.load(
        x_base + (ih + 0)[:, None, None] * stride_xh + (iw + 2)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 0 >= 0) & (ih + 0 < IN_H))[:, None, None]
        & ((iw + 2 >= 0) & (iw + 2 < 56))[None, :, None],
        other=0.0).reshape(BLOCK_M, SLOT)



    x_3 = tl.load(
        x_base + (ih + 1)[:, None, None] * stride_xh + (iw + 0)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 1 >= 0) & (ih + 1 < IN_H))[:, None, None]
        & ((iw + 0 >= 0) & (iw + 0 < 56))[None, :, None],
        other=0.0).reshape(BLOCK_M, SLOT)

    x_4 = tl.load(
        x_base + (ih + 1)[:, None, None] * stride_xh + (iw + 1)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 1 >= 0) & (ih + 1 < IN_H))[:, None, None]
        & ((iw + 1 >= 0) & (iw + 1 < 56))[None, :, None],
        other=0.0).reshape(BLOCK_M, SLOT)

    x_5 = tl.load(
        x_base + (ih + 1)[:, None, None] * stride_xh + (iw + 2)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 1 >= 0) & (ih + 1 < IN_H))[:, None, None]
        & ((iw + 2 >= 0) & (iw + 2 < 56))[None, :, None],
        other=0.0).reshape(BLOCK_M, SLOT)



    x_6 = tl.load(
        x_base + (ih + 2)[:, None, None] * stride_xh + (iw + 0)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 2 >= 0) & (ih + 2 < IN_H))[:, None, None]
        & ((iw + 0 >= 0) & (iw + 0 < 56))[None, :, None],
        other=0.0).reshape(BLOCK_M, SLOT)

    x_7 = tl.load(
        x_base + (ih + 2)[:, None, None] * stride_xh + (iw + 1)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 2 >= 0) & (ih + 2 < IN_H))[:, None, None]
        & ((iw + 1 >= 0) & (iw + 1 < 56))[None, :, None],
        other=0.0).reshape(BLOCK_M, SLOT)

    x_8 = tl.load(
        x_base + (ih + 2)[:, None, None] * stride_xh + (iw + 2)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 2 >= 0) & (ih + 2 < IN_H))[:, None, None]
        & ((iw + 2 >= 0) & (iw + 2 < 56))[None, :, None],
        other=0.0).reshape(BLOCK_M, SLOT)


    aw = tl.arange(0, TAPS * SLOT)

    w_0 = tl.load(W + (aw + 0)[:, None] + oc[None, :] * stride_wc_out,
                      mask=(aw < 384)[:, None] & (oc < OUT_C)[None, :], other=0.0)

    w_1 = tl.load(W + (aw + 384)[:, None] + oc[None, :] * stride_wc_out,
                      mask=(aw < 384)[:, None] & (oc < OUT_C)[None, :], other=0.0)

    w_2 = tl.load(W + (aw + 768)[:, None] + oc[None, :] * stride_wc_out,
                      mask=(aw < 384)[:, None] & (oc < OUT_C)[None, :], other=0.0)




    mask_c = (oc < OUT_C)[None, None, :]
    idx_c = oc[None, None, :]
    tmp1 = tl.load(in_ptr2 + (idx_c), (idx_c < 128), eviction_policy='evict_last').to(tl.float32)
    tmp3 = tl.load(in_ptr3 + (idx_c), (idx_c < 128), eviction_policy='evict_last').to(tl.float32)
    tmp10 = tl.load(in_ptr4 + (idx_c), (idx_c < 128), eviction_policy='evict_last').to(tl.float32)
    tmp12 = tl.load(in_ptr5 + (idx_c), (idx_c < 128), eviction_policy='evict_last').to(tl.float32)
    for part in tl.static_range(1):
        if part == 0:
            idx_h = oh[:, None, None]
            idx_w = ow[None, :, None]
            mask = (idx_h < OUT_H) & ((idx_w >= INNER_FROM) & (idx_w < INNER_TO)) & mask_c
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            none = tl.zeros((BLOCK_M, SLOT), dtype=x_0.dtype)











            acc = tl.dot(tl.join(tl.join(x_0, x_1), tl.join(x_2, none)).permute(0, 3, 2, 1).reshape(1 * BLOCK_M, 4 * SLOT), w_0, acc, allow_tf32=ALLOW_TF32)











            acc = tl.dot(tl.join(tl.join(x_3, x_4), tl.join(x_5, none)).permute(0, 3, 2, 1).reshape(1 * BLOCK_M, 4 * SLOT), w_1, acc, allow_tf32=ALLOW_TF32)











            acc = tl.dot(tl.join(tl.join(x_6, x_7), tl.join(x_8, none)).permute(0, 3, 2, 1).reshape(1 * BLOCK_M, 4 * SLOT), w_2, acc, allow_tf32=ALLOW_TF32)


            acc = layout_constraint(acc.reshape(BLOCK_H, BLOCK_W, BLOCK_N),
                                    BlockedLayout([1, 1, 1], [1, 1, 128], [1, 1, 1], [1, 0, 2]))

        xindex = idx_c + 128*idx_w + 3584*idx_h + 100352*idx_n
        tmp0 = acc.to(tl.float32)
        tmp2 = tmp1.to(tl.float32)
        tmp4 = tmp3.to(tl.float32)
        tmp5 = tl.full([1], 1e-05, tl.float32)
        tmp6 = tmp4 + tmp5
        tmp7 = libdevice.rsqrt(tmp6)
        tmp8 = tmp2 * tmp7
        tmp9 = tmp0 * tmp8
        tmp11 = tmp10.to(tl.float32)
        tmp13 = tmp12.to(tl.float32)
        tmp14 = tmp13 * tmp8
        tmp15 = tmp11 - tmp14
        tmp16 = tmp9 + tmp15
        tmp17 = tmp16.to(tl.float32)
        tmp18 = tl.full([1], 0, tl.int32)
        tmp19 = tl.maximum(tmp18, tmp17, tl.PropagateNan.ALL)
        tl.store(out_ptr1 + (tl.broadcast_to(xindex, [acc.shape[0], acc.shape[1], BLOCK_N])), tmp19, mask)
