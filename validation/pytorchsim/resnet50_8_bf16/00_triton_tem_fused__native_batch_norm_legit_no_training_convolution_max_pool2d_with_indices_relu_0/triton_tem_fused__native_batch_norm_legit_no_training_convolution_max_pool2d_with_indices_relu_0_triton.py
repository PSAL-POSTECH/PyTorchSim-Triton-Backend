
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
triton_meta={'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [1204224], "memory": "dram", "sizes": [8, 3, 224, 224], "strides": [150528, 1, 672, 3]}, {"role": "in", "dtype": "bfloat16", "shape": [9408], "memory": "dram", "sizes": [64, 3, 7, 7], "strides": [147, 1, 21, 3]}, {"role": "in", "dtype": "bfloat16", "shape": [64], "memory": "dram", "sizes": [64], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [64], "memory": "dram", "sizes": [64], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [64], "memory": "dram", "sizes": [64], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [64], "memory": "dram", "sizes": [64], "strides": [1]}, {"role": "out", "dtype": "bfloat16", "shape": [6422528], "memory": "dram", "sizes": [8, 64, 112, 112], "strides": [802816, 1, 7168, 64]}], "grid": [56, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'signature': {'arg_X': '*bf16', 'arg_W': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'in_ptr4': '*bf16', 'in_ptr5': '*bf16', 'out_ptr1': '*bf16'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_max_pool2d_with_indices_relu_0', 'backend_hash': '446F9308F70D595A12D2BEBB98C7AE178488D61A2F0338E63D94778079A0730B', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'KERNEL_H': 7, 'KERNEL_W': 7, 'STRIDE_H': 2, 'STRIDE_W': 2, 'PADDING_H': 3, 'PADDING_W': 3, 'ALLOW_TF32': False, 'BLOCK_H': 16, 'BLOCK_W': 128, 'BLOCK_M': 2048, 'BLOCK_N': 64, 'SLOT': 128, 'ROWS': 4, 'LAST_ROWS': 4, 'TAPS': 0, 'INNER_FROM': 2, 'INNER_TO': 111, 'BORDER': 3, 'BORDER_BLOCK': 4, 'IN_CHANNELS': 3, 'IN_WIDTH': 224, 'LANES': 128}},

)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_max_pool2d_with_indices_relu_0(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1):
    KERNEL_H : tl.constexpr = 7
    KERNEL_W : tl.constexpr = 7
    STRIDE_H : tl.constexpr = 2
    STRIDE_W : tl.constexpr = 2
    PADDING_H : tl.constexpr = 3
    PADDING_W : tl.constexpr = 3
    ALLOW_TF32 : tl.constexpr = False
    BLOCK_H : tl.constexpr = 16
    BLOCK_W : tl.constexpr = 128
    BLOCK_M : tl.constexpr = 2048
    BLOCK_N : tl.constexpr = 64
    SLOT : tl.constexpr = 128
    ROWS : tl.constexpr = 4
    LAST_ROWS : tl.constexpr = 4
    TAPS : tl.constexpr = 0
    INNER_FROM : tl.constexpr = 2
    INNER_TO : tl.constexpr = 111
    BORDER : tl.constexpr = 3
    BORDER_BLOCK : tl.constexpr = 4
    IN_CHANNELS : tl.constexpr = 3
    IN_WIDTH : tl.constexpr = 224
    LANES : tl.constexpr = 128
    INDEX_DTYPE : tl.constexpr = tl.int32
    X = arg_X
    W = arg_W

    OUT_H = 112
    OUT_W = 112
    OUT_C = 64
    IN_H = 224
    stride_xn = 150528
    stride_xh = 672
    stride_xw = 3
    stride_wc_out = 147
    stride_wh = 21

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
        x_base + (ih + 0)[:, None, None] * stride_xh + iw[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 0 >= 0) & (ih + 0 < IN_H))[:, None, None]
        & ((ow >= INNER_FROM) & (ow < INNER_TO))[None, :, None] & (at < 21)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)

    x_1 = tl.load(
        x_base + (ih + 1)[:, None, None] * stride_xh + iw[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 1 >= 0) & (ih + 1 < IN_H))[:, None, None]
        & ((ow >= INNER_FROM) & (ow < INNER_TO))[None, :, None] & (at < 21)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)

    x_2 = tl.load(
        x_base + (ih + 2)[:, None, None] * stride_xh + iw[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 2 >= 0) & (ih + 2 < IN_H))[:, None, None]
        & ((ow >= INNER_FROM) & (ow < INNER_TO))[None, :, None] & (at < 21)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)

    x_3 = tl.load(
        x_base + (ih + 3)[:, None, None] * stride_xh + iw[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 3 >= 0) & (ih + 3 < IN_H))[:, None, None]
        & ((ow >= INNER_FROM) & (ow < INNER_TO))[None, :, None] & (at < 21)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)

    x_4 = tl.load(
        x_base + (ih + 4)[:, None, None] * stride_xh + iw[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 4 >= 0) & (ih + 4 < IN_H))[:, None, None]
        & ((ow >= INNER_FROM) & (ow < INNER_TO))[None, :, None] & (at < 21)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)

    x_5 = tl.load(
        x_base + (ih + 5)[:, None, None] * stride_xh + iw[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 5 >= 0) & (ih + 5 < IN_H))[:, None, None]
        & ((ow >= INNER_FROM) & (ow < INNER_TO))[None, :, None] & (at < 21)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)

    x_6 = tl.load(
        x_base + (ih + 6)[:, None, None] * stride_xh + iw[None, :, None] * stride_xw + at[None, None, :],
        mask=((ih + 6 >= 0) & (ih + 6 < IN_H))[:, None, None]
        & ((ow >= INNER_FROM) & (ow < INNER_TO))[None, :, None] & (at < 21)[None, None, :],
        other=0.0).reshape(BLOCK_M, SLOT)



    kh = tl.arange(0, 4) + 0
    w_0 = tl.load(
        W + kh[:, None, None] * stride_wh + at[None, :, None] + oc[None, None, :] * stride_wc_out,
        mask=(kh < KERNEL_H)[:, None, None] & (at < 21)[None, :, None] & (oc < OUT_C)[None, None, :],
        other=0.0).reshape(4 * SLOT, BLOCK_N)


    kh = tl.arange(0, 4) + 4
    w_4 = tl.load(
        W + kh[:, None, None] * stride_wh + at[None, :, None] + oc[None, None, :] * stride_wc_out,
        mask=(kh < KERNEL_H)[:, None, None] & (at < 21)[None, :, None] & (oc < OUT_C)[None, None, :],
        other=0.0).reshape(4 * SLOT, BLOCK_N)







    b_0_0 = tl.load(
        x_base + (ih + 0)[:, None] * stride_xh + (at + -9)[None, :],
        mask=((ih + 0 >= 0) & (ih + 0 < IN_H))[:, None]
        & ((at >= 9) & (at < 21))[None, :],
        other=0.0)

    b_1_0 = tl.load(
        x_base + (ih + 1)[:, None] * stride_xh + (at + -9)[None, :],
        mask=((ih + 1 >= 0) & (ih + 1 < IN_H))[:, None]
        & ((at >= 9) & (at < 21))[None, :],
        other=0.0)

    b_2_0 = tl.load(
        x_base + (ih + 2)[:, None] * stride_xh + (at + -9)[None, :],
        mask=((ih + 2 >= 0) & (ih + 2 < IN_H))[:, None]
        & ((at >= 9) & (at < 21))[None, :],
        other=0.0)

    b_3_0 = tl.load(
        x_base + (ih + 3)[:, None] * stride_xh + (at + -9)[None, :],
        mask=((ih + 3 >= 0) & (ih + 3 < IN_H))[:, None]
        & ((at >= 9) & (at < 21))[None, :],
        other=0.0)

    b_4_0 = tl.load(
        x_base + (ih + 4)[:, None] * stride_xh + (at + -9)[None, :],
        mask=((ih + 4 >= 0) & (ih + 4 < IN_H))[:, None]
        & ((at >= 9) & (at < 21))[None, :],
        other=0.0)

    b_5_0 = tl.load(
        x_base + (ih + 5)[:, None] * stride_xh + (at + -9)[None, :],
        mask=((ih + 5 >= 0) & (ih + 5 < IN_H))[:, None]
        & ((at >= 9) & (at < 21))[None, :],
        other=0.0)

    b_6_0 = tl.load(
        x_base + (ih + 6)[:, None] * stride_xh + (at + -9)[None, :],
        mask=((ih + 6 >= 0) & (ih + 6 < IN_H))[:, None]
        & ((at >= 9) & (at < 21))[None, :],
        other=0.0)






    b_0_1 = tl.load(
        x_base + (ih + 0)[:, None] * stride_xh + (at + -3)[None, :],
        mask=((ih + 0 >= 0) & (ih + 0 < IN_H))[:, None]
        & ((at >= 3) & (at < 21))[None, :],
        other=0.0)

    b_1_1 = tl.load(
        x_base + (ih + 1)[:, None] * stride_xh + (at + -3)[None, :],
        mask=((ih + 1 >= 0) & (ih + 1 < IN_H))[:, None]
        & ((at >= 3) & (at < 21))[None, :],
        other=0.0)

    b_2_1 = tl.load(
        x_base + (ih + 2)[:, None] * stride_xh + (at + -3)[None, :],
        mask=((ih + 2 >= 0) & (ih + 2 < IN_H))[:, None]
        & ((at >= 3) & (at < 21))[None, :],
        other=0.0)

    b_3_1 = tl.load(
        x_base + (ih + 3)[:, None] * stride_xh + (at + -3)[None, :],
        mask=((ih + 3 >= 0) & (ih + 3 < IN_H))[:, None]
        & ((at >= 3) & (at < 21))[None, :],
        other=0.0)

    b_4_1 = tl.load(
        x_base + (ih + 4)[:, None] * stride_xh + (at + -3)[None, :],
        mask=((ih + 4 >= 0) & (ih + 4 < IN_H))[:, None]
        & ((at >= 3) & (at < 21))[None, :],
        other=0.0)

    b_5_1 = tl.load(
        x_base + (ih + 5)[:, None] * stride_xh + (at + -3)[None, :],
        mask=((ih + 5 >= 0) & (ih + 5 < IN_H))[:, None]
        & ((at >= 3) & (at < 21))[None, :],
        other=0.0)

    b_6_1 = tl.load(
        x_base + (ih + 6)[:, None] * stride_xh + (at + -3)[None, :],
        mask=((ih + 6 >= 0) & (ih + 6 < IN_H))[:, None]
        & ((at >= 3) & (at < 21))[None, :],
        other=0.0)






    b_0_2 = tl.load(
        x_base + (ih + 0)[:, None] * stride_xh + (at + 657)[None, :],
        mask=((ih + 0 >= 0) & (ih + 0 < IN_H))[:, None]
        & ((at >= 0) & (at < 15))[None, :],
        other=0.0)

    b_1_2 = tl.load(
        x_base + (ih + 1)[:, None] * stride_xh + (at + 657)[None, :],
        mask=((ih + 1 >= 0) & (ih + 1 < IN_H))[:, None]
        & ((at >= 0) & (at < 15))[None, :],
        other=0.0)

    b_2_2 = tl.load(
        x_base + (ih + 2)[:, None] * stride_xh + (at + 657)[None, :],
        mask=((ih + 2 >= 0) & (ih + 2 < IN_H))[:, None]
        & ((at >= 0) & (at < 15))[None, :],
        other=0.0)

    b_3_2 = tl.load(
        x_base + (ih + 3)[:, None] * stride_xh + (at + 657)[None, :],
        mask=((ih + 3 >= 0) & (ih + 3 < IN_H))[:, None]
        & ((at >= 0) & (at < 15))[None, :],
        other=0.0)

    b_4_2 = tl.load(
        x_base + (ih + 4)[:, None] * stride_xh + (at + 657)[None, :],
        mask=((ih + 4 >= 0) & (ih + 4 < IN_H))[:, None]
        & ((at >= 0) & (at < 15))[None, :],
        other=0.0)

    b_5_2 = tl.load(
        x_base + (ih + 5)[:, None] * stride_xh + (at + 657)[None, :],
        mask=((ih + 5 >= 0) & (ih + 5 < IN_H))[:, None]
        & ((at >= 0) & (at < 15))[None, :],
        other=0.0)

    b_6_2 = tl.load(
        x_base + (ih + 6)[:, None] * stride_xh + (at + 657)[None, :],
        mask=((ih + 6 >= 0) & (ih + 6 < IN_H))[:, None]
        & ((at >= 0) & (at < 15))[None, :],
        other=0.0)



    mask_c = (oc < OUT_C)[None, None, :]
    idx_c = oc[None, None, :]
    tmp1 = tl.load(in_ptr2 + (idx_c), (idx_c < 64), eviction_policy='evict_last').to(tl.float32)
    tmp3 = tl.load(in_ptr3 + (idx_c), (idx_c < 64), eviction_policy='evict_last').to(tl.float32)
    tmp10 = tl.load(in_ptr4 + (idx_c), (idx_c < 64), eviction_policy='evict_last').to(tl.float32)
    tmp12 = tl.load(in_ptr5 + (idx_c), (idx_c < 64), eviction_policy='evict_last').to(tl.float32)
    for part in tl.static_range(2):
        if part == 0:
            idx_h = oh[:, None, None]
            idx_w = ow[None, :, None]
            mask = (idx_h < OUT_H) & ((idx_w >= INNER_FROM) & (idx_w < INNER_TO)) & mask_c
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            none = tl.zeros((BLOCK_M, SLOT), dtype=x_0.dtype)













            acc = tl.dot(tl.join(tl.join(x_0, x_1), tl.join(x_2, x_3)).permute(0, 3, 2, 1).reshape(1 * BLOCK_M, 4 * SLOT), w_0, acc, allow_tf32=ALLOW_TF32)












            acc = tl.dot(tl.join(tl.join(x_4, x_5), tl.join(x_6, none)).permute(0, 3, 2, 1).reshape(1 * BLOCK_M, 4 * SLOT), w_4, acc, allow_tf32=ALLOW_TF32)

            acc = layout_constraint(acc.reshape(BLOCK_H, BLOCK_W, BLOCK_N),
                                    BlockedLayout([1, 1, 1], [1, 1, 128], [1, 1, 1], [1, 0, 2]))

        else:
            side = tl.arange(0, BORDER_BLOCK)
            side = tl.where(side < INNER_FROM, side, side - INNER_FROM + INNER_TO)
            idx_h = oh[None, :, None]
            idx_w = side[:, None, None]
            mask = (idx_h < OUT_H) & (idx_w < OUT_W) & mask_c
            acc = tl.zeros((BORDER_BLOCK * BLOCK_H, BLOCK_N), dtype=tl.float32)
            none = tl.zeros((BLOCK_H, SLOT), dtype=x_0.dtype)












































            acc = tl.dot(tl.join(tl.join(tl.join(tl.join(b_0_0, b_1_0), tl.join(b_2_0, b_3_0)), tl.join(tl.join(b_0_1, b_1_1), tl.join(b_2_1, b_3_1))), tl.join(tl.join(tl.join(b_0_2, b_1_2), tl.join(b_2_2, b_3_2)), tl.join(tl.join(none, none), tl.join(none, none)))).permute(5, 4, 0, 3, 2, 1).reshape(4 * BLOCK_H, 4 * SLOT), w_0, acc, allow_tf32=ALLOW_TF32)












































            acc = tl.dot(tl.join(tl.join(tl.join(tl.join(b_4_0, b_5_0), tl.join(b_6_0, none)), tl.join(tl.join(b_4_1, b_5_1), tl.join(b_6_1, none))), tl.join(tl.join(tl.join(b_4_2, b_5_2), tl.join(b_6_2, none)), tl.join(tl.join(none, none), tl.join(none, none)))).permute(5, 4, 0, 3, 2, 1).reshape(4 * BLOCK_H, 4 * SLOT), w_4, acc, allow_tf32=ALLOW_TF32)

            acc = layout_constraint(acc.reshape(BORDER_BLOCK, BLOCK_H, BLOCK_N),
                                    BlockedLayout([1, 1, 1], [1, 1, 128], [1, 1, 1], [1, 0, 2]))

        xindex = idx_c + 64*idx_w + 7168*idx_h + 802816*idx_n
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
