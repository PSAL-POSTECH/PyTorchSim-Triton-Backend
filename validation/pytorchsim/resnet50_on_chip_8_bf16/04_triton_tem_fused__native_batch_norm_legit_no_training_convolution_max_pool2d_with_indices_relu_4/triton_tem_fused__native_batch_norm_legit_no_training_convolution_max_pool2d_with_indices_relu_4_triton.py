
from triton.experimental.gluon.language import BlockedLayout
from triton.language.extra.pytorchsim import layout_constraint

import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties

@triton_heuristics.template(

num_stages=1,
num_warps=1,
triton_meta={'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [1605632], "memory": "scratchpad", "sizes": [8, 64, 56, 56], "strides": [200704, 1, 3584, 64]}, {"role": "in", "dtype": "bfloat16", "shape": [36864], "memory": "scratchpad", "sizes": [64, 64, 3, 3], "strides": [1, 64, 12288, 4096]}, {"role": "in", "dtype": "float32", "shape": [64], "memory": "scratchpad", "sizes": [64], "strides": [1]}, {"role": "in", "dtype": "float32", "shape": [64], "memory": "scratchpad", "sizes": [64], "strides": [1]}, {"role": "out", "dtype": "bfloat16", "shape": [1605632], "memory": "scratchpad", "sizes": [8, 64, 56, 56], "strides": [200704, 1, 3584, 64]}], "grid": [8, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'signature': {'arg_X': '*bf16', 'arg_W': '*bf16', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr1': '*bf16'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_max_pool2d_with_indices_relu_4', 'backend_hash': 'F9778B3D84A6C10DF5FE69389882D9F729A5059C13917BF58BE9D4E91E424D75', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'ALLOW_TF32': True, 'KERNEL_H': 3, 'KERNEL_W': 3, 'STRIDE_H': 1, 'STRIDE_W': 1, 'PADDING_H': 1, 'PADDING_W': 1, 'IN_CHANNELS': 64, 'IN_WIDTH': 56, 'LANES': 128, 'BLOCK_H': 64, 'BLOCK_W': 64, 'BLOCK_M': 4096, 'BLOCK_N': 64, 'SLOT': 64, 'ROWS': 1, 'LAST_ROWS': 1, 'TAPS': 9, 'INNER_FROM': 0, 'INNER_TO': 56, 'BORDER': 0, 'LEFT_BLOCK': 0, 'RIGHT_BLOCK': 0}},

)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_max_pool2d_with_indices_relu_4(arg_X, arg_W, in_ptr2, in_ptr3, out_ptr1):
    ALLOW_TF32 : tl.constexpr = True
    KERNEL_H : tl.constexpr = 3
    KERNEL_W : tl.constexpr = 3
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 1
    PADDING_W : tl.constexpr = 1
    IN_CHANNELS : tl.constexpr = 64
    IN_WIDTH : tl.constexpr = 56
    LANES : tl.constexpr = 128
    BLOCK_H : tl.constexpr = 64
    BLOCK_W : tl.constexpr = 64
    BLOCK_M : tl.constexpr = 4096
    BLOCK_N : tl.constexpr = 64
    SLOT : tl.constexpr = 64
    ROWS : tl.constexpr = 1
    LAST_ROWS : tl.constexpr = 1
    TAPS : tl.constexpr = 9
    INNER_FROM : tl.constexpr = 0
    INNER_TO : tl.constexpr = 56
    BORDER : tl.constexpr = 0
    LEFT_BLOCK : tl.constexpr = 0
    RIGHT_BLOCK : tl.constexpr = 0
    INDEX_DTYPE : tl.constexpr = tl.int32
    X = arg_X
    W = arg_W

    OUT_H = 56
    OUT_W = 56
    OUT_C = 64
    IN_H = 56
    stride_xn = 200704
    stride_xh = 3584
    stride_xw = 64
    stride_wc_out = 1
    stride_wc = 64
    stride_wh = 12288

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
        mask=((ih + 0 >= 0) & (ih + 0 < IN_H) & (oh < OUT_H))[:, None, None]
        & ((iw + 0 >= 0) & (iw + 0 < IN_WIDTH) & (ow < OUT_W))[None, :, None]
        & (at < IN_CHANNELS)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)
    w_0 = tl.load(
        W + 0 * stride_wh + 0 * 4096 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < OUT_C)[None, :], other=0.0)

    x_1 = tl.load(
        x_base + (ih + 0)[:, None, None] * stride_xh + (iw + 1)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 0 >= 0) & (ih + 0 < IN_H) & (oh < OUT_H))[:, None, None]
        & ((iw + 1 >= 0) & (iw + 1 < IN_WIDTH) & (ow < OUT_W))[None, :, None]
        & (at < IN_CHANNELS)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)
    w_1 = tl.load(
        W + 0 * stride_wh + 1 * 4096 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < OUT_C)[None, :], other=0.0)

    x_2 = tl.load(
        x_base + (ih + 0)[:, None, None] * stride_xh + (iw + 2)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 0 >= 0) & (ih + 0 < IN_H) & (oh < OUT_H))[:, None, None]
        & ((iw + 2 >= 0) & (iw + 2 < IN_WIDTH) & (ow < OUT_W))[None, :, None]
        & (at < IN_CHANNELS)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)
    w_2 = tl.load(
        W + 0 * stride_wh + 2 * 4096 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < OUT_C)[None, :], other=0.0)



    x_3 = tl.load(
        x_base + (ih + 1)[:, None, None] * stride_xh + (iw + 0)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 1 >= 0) & (ih + 1 < IN_H) & (oh < OUT_H))[:, None, None]
        & ((iw + 0 >= 0) & (iw + 0 < IN_WIDTH) & (ow < OUT_W))[None, :, None]
        & (at < IN_CHANNELS)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)
    w_3 = tl.load(
        W + 1 * stride_wh + 0 * 4096 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < OUT_C)[None, :], other=0.0)

    x_4 = tl.load(
        x_base + (ih + 1)[:, None, None] * stride_xh + (iw + 1)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 1 >= 0) & (ih + 1 < IN_H) & (oh < OUT_H))[:, None, None]
        & ((iw + 1 >= 0) & (iw + 1 < IN_WIDTH) & (ow < OUT_W))[None, :, None]
        & (at < IN_CHANNELS)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)
    w_4 = tl.load(
        W + 1 * stride_wh + 1 * 4096 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < OUT_C)[None, :], other=0.0)

    x_5 = tl.load(
        x_base + (ih + 1)[:, None, None] * stride_xh + (iw + 2)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 1 >= 0) & (ih + 1 < IN_H) & (oh < OUT_H))[:, None, None]
        & ((iw + 2 >= 0) & (iw + 2 < IN_WIDTH) & (ow < OUT_W))[None, :, None]
        & (at < IN_CHANNELS)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)
    w_5 = tl.load(
        W + 1 * stride_wh + 2 * 4096 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < OUT_C)[None, :], other=0.0)



    x_6 = tl.load(
        x_base + (ih + 2)[:, None, None] * stride_xh + (iw + 0)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 2 >= 0) & (ih + 2 < IN_H) & (oh < OUT_H))[:, None, None]
        & ((iw + 0 >= 0) & (iw + 0 < IN_WIDTH) & (ow < OUT_W))[None, :, None]
        & (at < IN_CHANNELS)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)
    w_6 = tl.load(
        W + 2 * stride_wh + 0 * 4096 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < OUT_C)[None, :], other=0.0)

    x_7 = tl.load(
        x_base + (ih + 2)[:, None, None] * stride_xh + (iw + 1)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 2 >= 0) & (ih + 2 < IN_H) & (oh < OUT_H))[:, None, None]
        & ((iw + 1 >= 0) & (iw + 1 < IN_WIDTH) & (ow < OUT_W))[None, :, None]
        & (at < IN_CHANNELS)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)
    w_7 = tl.load(
        W + 2 * stride_wh + 1 * 4096 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < OUT_C)[None, :], other=0.0)

    x_8 = tl.load(
        x_base + (ih + 2)[:, None, None] * stride_xh + (iw + 2)[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 2 >= 0) & (ih + 2 < IN_H) & (oh < OUT_H))[:, None, None]
        & ((iw + 2 >= 0) & (iw + 2 < IN_WIDTH) & (ow < OUT_W))[None, :, None]
        & (at < IN_CHANNELS)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)
    w_8 = tl.load(
        W + 2 * stride_wh + 2 * 4096 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < OUT_C)[None, :], other=0.0)





    mask_c = (oc < OUT_C)[None, None, :]
    idx_c = oc[None, None, :]
    tmp1 = tl.load(in_ptr2 + (idx_c), (idx_c < 64), eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr3 + (idx_c), (idx_c < 64), eviction_policy='evict_last')
    for part in tl.static_range(1):
        if part == 0:
            idx_h = oh[:, None, None]
            idx_w = ow[None, :, None]
            mask = (idx_h < OUT_H) & ((idx_w >= INNER_FROM) & (idx_w < INNER_TO)) & mask_c
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            none = tl.zeros((BLOCK_M, SLOT), dtype=x_0.dtype)

            acc = tl.dot(x_0, w_0, acc, allow_tf32=ALLOW_TF32)

            acc = tl.dot(x_1, w_1, acc, allow_tf32=ALLOW_TF32)

            acc = tl.dot(x_2, w_2, acc, allow_tf32=ALLOW_TF32)

            acc = tl.dot(x_3, w_3, acc, allow_tf32=ALLOW_TF32)

            acc = tl.dot(x_4, w_4, acc, allow_tf32=ALLOW_TF32)

            acc = tl.dot(x_5, w_5, acc, allow_tf32=ALLOW_TF32)

            acc = tl.dot(x_6, w_6, acc, allow_tf32=ALLOW_TF32)

            acc = tl.dot(x_7, w_7, acc, allow_tf32=ALLOW_TF32)

            acc = tl.dot(x_8, w_8, acc, allow_tf32=ALLOW_TF32)


            acc = layout_constraint(acc.reshape(BLOCK_H, BLOCK_W, BLOCK_N),
                                    BlockedLayout([1, 1, 1], [1, 1, 128], [1, 1, 1], [1, 0, 2]))

        xindex = idx_c + 64*idx_w + 3584*idx_h + 200704*idx_n
        tmp0 = acc.to(tl.float32)
        tmp2 = tmp0 * tmp1
        tmp4 = tmp2 + tmp3
        tmp5 = tmp4.to(tl.bfloat16)
        tmp6 = tmp5.to(tl.float32)
        tmp7 = tmp6.to(tl.bfloat16)
        tmp8 = tmp7.to(tl.float32)
        tmp9 = tmp8.to(tl.bfloat16)
        tmp10 = tmp9.to(tl.float32)
        tmp11 = tl.full([1], 0, tl.int32)
        tmp12 = tl.maximum(tmp11, tmp10, tl.PropagateNan.ALL)
        tmp13 = tmp12.to(tl.bfloat16)
        tmp14 = tmp13.to(tl.float32)
        tl.store(out_ptr1 + (tl.broadcast_to(xindex, [acc.shape[0], acc.shape[1], BLOCK_N])), tmp14, mask)
