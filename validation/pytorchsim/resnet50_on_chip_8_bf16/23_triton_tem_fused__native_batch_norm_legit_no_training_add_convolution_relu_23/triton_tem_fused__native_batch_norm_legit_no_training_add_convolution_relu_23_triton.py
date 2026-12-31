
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
triton_meta={'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [3211264], "memory": "scratchpad", "sizes": [8, 512, 28, 28], "strides": [401408, 1, 14336, 512]}, {"role": "in", "dtype": "bfloat16", "shape": [524288], "memory": "scratchpad", "sizes": [1024, 512, 1, 1], "strides": [1, 1024, 524288, 524288]}, {"role": "in", "dtype": "bfloat16", "shape": [1605632], "memory": "scratchpad", "sizes": [1568, 1024], "strides": [1024, 1]}, {"role": "in", "dtype": "float32", "shape": [1024], "memory": "scratchpad", "sizes": [1024], "strides": [1]}, {"role": "in", "dtype": "float32", "shape": [1024], "memory": "scratchpad", "sizes": [1024], "strides": [1]}, {"role": "in", "dtype": "float32", "shape": [1024], "memory": "scratchpad", "sizes": [1024], "strides": [1]}, {"role": "in", "dtype": "float32", "shape": [1024], "memory": "scratchpad", "sizes": [1024], "strides": [1]}, {"role": "out", "dtype": "bfloat16", "shape": [1605632], "memory": "scratchpad", "sizes": [8, 1024, 14, 14], "strides": [200704, 1, 14336, 1024]}], "grid": [8, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'signature': {'arg_X': '*bf16', 'arg_W': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr1': '*bf16'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_add_convolution_relu_23', 'backend_hash': 'F9778B3D84A6C10DF5FE69389882D9F729A5059C13917BF58BE9D4E91E424D75', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'ALLOW_TF32': True, 'KERNEL_H': 1, 'KERNEL_W': 1, 'STRIDE_H': 2, 'STRIDE_W': 2, 'PADDING_H': 0, 'PADDING_W': 0, 'IN_CHANNELS': 512, 'IN_WIDTH': 28, 'LANES': 128, 'BLOCK_H': 16, 'BLOCK_W': 16, 'BLOCK_M': 256, 'BLOCK_N': 1024, 'SLOT': 512, 'ROWS': 1, 'LAST_ROWS': 1, 'TAPS': 1, 'INNER_FROM': 0, 'INNER_TO': 14, 'BORDER': 0, 'LEFT_BLOCK': 0, 'RIGHT_BLOCK': 0}},

)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_add_convolution_relu_23(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr1):
    ALLOW_TF32 : tl.constexpr = True
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 2
    STRIDE_W : tl.constexpr = 2
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    IN_CHANNELS : tl.constexpr = 512
    IN_WIDTH : tl.constexpr = 28
    LANES : tl.constexpr = 128
    BLOCK_H : tl.constexpr = 16
    BLOCK_W : tl.constexpr = 16
    BLOCK_M : tl.constexpr = 256
    BLOCK_N : tl.constexpr = 1024
    SLOT : tl.constexpr = 512
    ROWS : tl.constexpr = 1
    LAST_ROWS : tl.constexpr = 1
    TAPS : tl.constexpr = 1
    INNER_FROM : tl.constexpr = 0
    INNER_TO : tl.constexpr = 14
    BORDER : tl.constexpr = 0
    LEFT_BLOCK : tl.constexpr = 0
    RIGHT_BLOCK : tl.constexpr = 0
    INDEX_DTYPE : tl.constexpr = tl.int32
    X = arg_X
    W = arg_W

    OUT_H = 14
    OUT_W = 14
    OUT_C = 1024
    IN_H = 28
    stride_xn = 401408
    stride_xh = 14336
    stride_xw = 512
    stride_wc_out = 1
    stride_wc = 1024
    stride_wh = 524288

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
        W + 0 * stride_wh + 0 * 524288 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < OUT_C)[None, :], other=0.0)





    mask_c = (oc < OUT_C)[None, None, :]
    idx_c = oc[None, None, :]
    tmp2 = tl.load(in_ptr3 + (idx_c), (idx_c < 1024), eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr4 + (idx_c), (idx_c < 1024), eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr5 + (idx_c), (idx_c < 1024), eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (idx_c), (idx_c < 1024), eviction_policy='evict_last')
    for part in tl.static_range(1):
        if part == 0:
            idx_h = oh[:, None, None]
            idx_w = ow[None, :, None]
            mask = (idx_h < OUT_H) & ((idx_w >= INNER_FROM) & (idx_w < INNER_TO)) & mask_c
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            none = tl.zeros((BLOCK_M, SLOT), dtype=x_0.dtype)

            acc = tl.dot(x_0, w_0, acc, allow_tf32=ALLOW_TF32)


            acc = layout_constraint(acc.reshape(BLOCK_H, BLOCK_W, BLOCK_N),
                                    BlockedLayout([1, 1, 1], [1, 1, 128], [1, 1, 1], [1, 0, 2]))

        xindex = idx_c + 1024*idx_w + 14336*idx_h + 200704*idx_n
        tmp0 = tl.load(in_ptr2 + (tl.broadcast_to(xindex, [acc.shape[0], acc.shape[1], BLOCK_N])), mask, eviction_policy='evict_last').to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp3 = tmp1 * tmp2
        tmp5 = tmp3 + tmp4
        tmp6 = tmp5.to(tl.bfloat16)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tmp7.to(tl.bfloat16)
        tmp9 = tmp8.to(tl.float32)
        tmp10 = tmp9.to(tl.bfloat16)
        tmp11 = tmp10.to(tl.float32)
        tmp12 = acc.to(tl.float32)
        tmp14 = tmp12 * tmp13
        tmp16 = tmp14 + tmp15
        tmp17 = tmp16.to(tl.bfloat16)
        tmp18 = tmp17.to(tl.float32)
        tmp19 = tmp18.to(tl.bfloat16)
        tmp20 = tmp19.to(tl.float32)
        tmp21 = tmp20.to(tl.bfloat16)
        tmp22 = tmp21.to(tl.float32)
        tmp23 = tmp11 + tmp22
        tmp24 = tmp23.to(tl.bfloat16)
        tmp25 = tmp24.to(tl.float32)
        tmp26 = tmp25.to(tl.bfloat16)
        tmp27 = tmp26.to(tl.float32)
        tmp28 = tl.full([1], 0, tl.int32)
        tmp29 = tl.maximum(tmp28, tmp27, tl.PropagateNan.ALL)
        tmp30 = tmp29.to(tl.bfloat16)
        tmp31 = tmp30.to(tl.float32)
        tl.store(out_ptr1 + (tl.broadcast_to(xindex, [acc.shape[0], acc.shape[1], BLOCK_N])), tmp31, mask)
