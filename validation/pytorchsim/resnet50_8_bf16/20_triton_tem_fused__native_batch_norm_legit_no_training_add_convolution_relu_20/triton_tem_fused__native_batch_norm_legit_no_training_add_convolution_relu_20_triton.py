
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
triton_meta={'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [3211264], "memory": "dram", "sizes": [8, 512, 28, 28], "strides": [401408, 1, 14336, 512]}, {"role": "in", "dtype": "bfloat16", "shape": [524288], "memory": "dram", "sizes": [1024, 512, 1, 1], "strides": [512, 1, 512, 512]}, {"role": "in", "dtype": "bfloat16", "shape": [1605632], "memory": "dram", "sizes": [1568, 1024], "strides": [1024, 1]}, {"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "dram", "sizes": [1024], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "dram", "sizes": [1024], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "dram", "sizes": [1024], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "dram", "sizes": [1024], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "dram", "sizes": [1024], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "dram", "sizes": [1024], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "dram", "sizes": [1024], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "dram", "sizes": [1024], "strides": [1]}, {"role": "out", "dtype": "bfloat16", "shape": [1605632], "memory": "dram", "sizes": [8, 1024, 14, 14], "strides": [200704, 1, 14336, 1024]}, {"role": "out", "dtype": "bfloat16", "shape": [1605632], "memory": "dram", "sizes": [8, 1024, 14, 14], "strides": [200704, 1, 14336, 1024]}], "grid": [8, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'signature': {'arg_X': '*bf16', 'arg_W': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'in_ptr4': '*bf16', 'in_ptr5': '*bf16', 'in_ptr6': '*bf16', 'in_ptr7': '*bf16', 'in_ptr8': '*bf16', 'in_ptr9': '*bf16', 'in_ptr10': '*bf16', 'out_ptr1': '*bf16', 'out_ptr2': '*bf16'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_add_convolution_relu_20', 'backend_hash': '27097FCD86E4C8E2CF73E52FC7C18D75AD035859D389322D34D0E39D1B402EB2', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'KERNEL_H': 1, 'KERNEL_W': 1, 'STRIDE_H': 2, 'STRIDE_W': 2, 'PADDING_H': 0, 'PADDING_W': 0, 'ALLOW_TF32': False, 'BLOCK_H': 16, 'BLOCK_W': 16, 'BLOCK_M': 256, 'BLOCK_N': 1024, 'SLOT': 512, 'ROWS': 1, 'LAST_ROWS': 1, 'TAPS': 1, 'INNER_FROM': 0, 'INNER_TO': 14, 'BORDER': 0, 'BORDER_BLOCK': 0, 'IN_CHANNELS': 512, 'IN_WIDTH': 28, 'LANES': 128}},

)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_add_convolution_relu_20(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, out_ptr1, out_ptr2):
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 2
    STRIDE_W : tl.constexpr = 2
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    ALLOW_TF32 : tl.constexpr = False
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
    BORDER_BLOCK : tl.constexpr = 0
    IN_CHANNELS : tl.constexpr = 512
    IN_WIDTH : tl.constexpr = 28
    LANES : tl.constexpr = 128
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
    stride_wc_out = 512
    stride_wh = 512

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
        & ((iw + 0 >= 0) & (iw + 0 < 28))[None, :, None],
        other=0.0).reshape(BLOCK_M, SLOT)


    aw = tl.arange(0, TAPS * SLOT)

    w_0 = tl.load(W + (aw + 0)[:, None] + oc[None, :] * stride_wc_out,
                      mask=(aw < 512)[:, None] & (oc < OUT_C)[None, :], other=0.0)




    mask_c = (oc < OUT_C)[None, None, :]
    idx_c = oc[None, None, :]
    tmp2 = tl.load(in_ptr3 + (idx_c), (idx_c < 1024), eviction_policy='evict_last').to(tl.float32)
    tmp4 = tl.load(in_ptr4 + (idx_c), (idx_c < 1024), eviction_policy='evict_last').to(tl.float32)
    tmp11 = tl.load(in_ptr5 + (idx_c), (idx_c < 1024), eviction_policy='evict_last').to(tl.float32)
    tmp13 = tl.load(in_ptr6 + (idx_c), (idx_c < 1024), eviction_policy='evict_last').to(tl.float32)
    tmp20 = tl.load(in_ptr7 + (idx_c), (idx_c < 1024), eviction_policy='evict_last').to(tl.float32)
    tmp22 = tl.load(in_ptr8 + (idx_c), (idx_c < 1024), eviction_policy='evict_last').to(tl.float32)
    tmp28 = tl.load(in_ptr9 + (idx_c), (idx_c < 1024), eviction_policy='evict_last').to(tl.float32)
    tmp30 = tl.load(in_ptr10 + (idx_c), (idx_c < 1024), eviction_policy='evict_last').to(tl.float32)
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
        tmp3 = tmp2.to(tl.float32)
        tmp5 = tmp4.to(tl.float32)
        tmp6 = tl.full([1], 1e-05, tl.float32)
        tmp7 = tmp5 + tmp6
        tmp8 = libdevice.rsqrt(tmp7)
        tmp9 = tmp3 * tmp8
        tmp10 = tmp1 * tmp9
        tmp12 = tmp11.to(tl.float32)
        tmp14 = tmp13.to(tl.float32)
        tmp15 = tmp14 * tmp9
        tmp16 = tmp12 - tmp15
        tmp17 = tmp10 + tmp16
        tmp18 = tmp17.to(tl.float32)
        tmp19 = acc.to(tl.float32)
        tmp21 = tmp20.to(tl.float32)
        tmp23 = tmp22.to(tl.float32)
        tmp24 = tmp23 + tmp6
        tmp25 = libdevice.rsqrt(tmp24)
        tmp26 = tmp21 * tmp25
        tmp27 = tmp19 * tmp26
        tmp29 = tmp28.to(tl.float32)
        tmp31 = tmp30.to(tl.float32)
        tmp32 = tmp31 * tmp26
        tmp33 = tmp29 - tmp32
        tmp34 = tmp27 + tmp33
        tmp35 = tmp34.to(tl.float32)
        tmp36 = tmp18 + tmp35
        tmp37 = tl.full([1], 0, tl.int32)
        tmp38 = tl.maximum(tmp37, tmp36, tl.PropagateNan.ALL)
        tl.store(out_ptr1 + (tl.broadcast_to(xindex, [acc.shape[0], acc.shape[1], BLOCK_N])), tmp36, mask)
        tl.store(out_ptr2 + (tl.broadcast_to(xindex, [acc.shape[0], acc.shape[1], BLOCK_N])), tmp38, mask)
