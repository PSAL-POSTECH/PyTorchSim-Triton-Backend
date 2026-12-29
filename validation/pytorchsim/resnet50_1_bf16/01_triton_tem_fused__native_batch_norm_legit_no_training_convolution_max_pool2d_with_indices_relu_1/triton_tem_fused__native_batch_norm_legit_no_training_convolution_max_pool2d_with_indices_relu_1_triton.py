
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
triton_meta={'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [802816], "memory": "dram", "sizes": [1, 64, 112, 112], "strides": [802816, 1, 7168, 64]}, {"role": "out", "dtype": "bfloat16", "shape": [200704], "memory": "dram", "sizes": [1, 56, 56, 64], "strides": [200704, 3584, 64, 1]}], "grid": [7, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'signature': {'arg_X': '*bf16', 'out_ptr0': '*bf16'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_max_pool2d_with_indices_relu_1', 'backend_hash': '446F9308F70D595A12D2BEBB98C7AE178488D61A2F0338E63D94778079A0730B', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'KERNEL_H': 3, 'KERNEL_W': 3, 'STRIDE_H': 2, 'STRIDE_W': 2, 'PADDING_H': 1, 'PADDING_W': 1, 'DILATION_H': 1, 'DILATION_W': 1, 'BLOCK_H': 8, 'BLOCK_W': 64, 'BLOCK_C': 64, 'LANES': [1, 1, 128], 'CHANNELS_LAST': True}},

)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_max_pool2d_with_indices_relu_1(arg_X, out_ptr0):
    KERNEL_H : tl.constexpr = 3
    KERNEL_W : tl.constexpr = 3
    STRIDE_H : tl.constexpr = 2
    STRIDE_W : tl.constexpr = 2
    PADDING_H : tl.constexpr = 1
    PADDING_W : tl.constexpr = 1
    DILATION_H : tl.constexpr = 1
    DILATION_W : tl.constexpr = 1
    BLOCK_H : tl.constexpr = 8
    BLOCK_W : tl.constexpr = 64
    BLOCK_C : tl.constexpr = 64
    LANES : tl.constexpr = [1, 1, 128]
    CHANNELS_LAST : tl.constexpr = True
    INDEX_DTYPE : tl.constexpr = tl.int32
    X = arg_X

    OUT_H = 56
    OUT_W = 56
    OUT_C = 64
    IN_H = 112
    IN_W = 112

    tiles_h = tl.cdiv(OUT_H, BLOCK_H)
    tile = tl.program_id(0).to(INDEX_DTYPE)
    idx_n = tile // tiles_h
    oh = (tile % tiles_h) * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = tl.arange(0, BLOCK_W)
    oc = tl.program_id(1).to(INDEX_DTYPE) * BLOCK_C + tl.arange(0, BLOCK_C)
    x_base = X + idx_n * 802816




    ih = oh * STRIDE_H + -1
    iw = ow * STRIDE_W + -1
    x_0_0 = tl.load(
        x_base + ih[:, None, None] * 7168 + iw[None, :, None] * 64
        + oc[None, None, :] * 1,
        mask=((ih >= 0) & (ih < IN_H))[:, None, None] & ((iw >= 0) & (iw < IN_W))[None, :, None]
        & (oc < OUT_C)[None, None, :],
        other=float("-inf"))


    ih = oh * STRIDE_H + -1
    iw = ow * STRIDE_W + 0
    x_0_1 = tl.load(
        x_base + ih[:, None, None] * 7168 + iw[None, :, None] * 64
        + oc[None, None, :] * 1,
        mask=((ih >= 0) & (ih < IN_H))[:, None, None] & ((iw >= 0) & (iw < IN_W))[None, :, None]
        & (oc < OUT_C)[None, None, :],
        other=float("-inf"))


    ih = oh * STRIDE_H + -1
    iw = ow * STRIDE_W + 1
    x_0_2 = tl.load(
        x_base + ih[:, None, None] * 7168 + iw[None, :, None] * 64
        + oc[None, None, :] * 1,
        mask=((ih >= 0) & (ih < IN_H))[:, None, None] & ((iw >= 0) & (iw < IN_W))[None, :, None]
        & (oc < OUT_C)[None, None, :],
        other=float("-inf"))




    ih = oh * STRIDE_H + 0
    iw = ow * STRIDE_W + -1
    x_1_0 = tl.load(
        x_base + ih[:, None, None] * 7168 + iw[None, :, None] * 64
        + oc[None, None, :] * 1,
        mask=((ih >= 0) & (ih < IN_H))[:, None, None] & ((iw >= 0) & (iw < IN_W))[None, :, None]
        & (oc < OUT_C)[None, None, :],
        other=float("-inf"))


    ih = oh * STRIDE_H + 0
    iw = ow * STRIDE_W + 0
    x_1_1 = tl.load(
        x_base + ih[:, None, None] * 7168 + iw[None, :, None] * 64
        + oc[None, None, :] * 1,
        mask=((ih >= 0) & (ih < IN_H))[:, None, None] & ((iw >= 0) & (iw < IN_W))[None, :, None]
        & (oc < OUT_C)[None, None, :],
        other=float("-inf"))


    ih = oh * STRIDE_H + 0
    iw = ow * STRIDE_W + 1
    x_1_2 = tl.load(
        x_base + ih[:, None, None] * 7168 + iw[None, :, None] * 64
        + oc[None, None, :] * 1,
        mask=((ih >= 0) & (ih < IN_H))[:, None, None] & ((iw >= 0) & (iw < IN_W))[None, :, None]
        & (oc < OUT_C)[None, None, :],
        other=float("-inf"))




    ih = oh * STRIDE_H + 1
    iw = ow * STRIDE_W + -1
    x_2_0 = tl.load(
        x_base + ih[:, None, None] * 7168 + iw[None, :, None] * 64
        + oc[None, None, :] * 1,
        mask=((ih >= 0) & (ih < IN_H))[:, None, None] & ((iw >= 0) & (iw < IN_W))[None, :, None]
        & (oc < OUT_C)[None, None, :],
        other=float("-inf"))


    ih = oh * STRIDE_H + 1
    iw = ow * STRIDE_W + 0
    x_2_1 = tl.load(
        x_base + ih[:, None, None] * 7168 + iw[None, :, None] * 64
        + oc[None, None, :] * 1,
        mask=((ih >= 0) & (ih < IN_H))[:, None, None] & ((iw >= 0) & (iw < IN_W))[None, :, None]
        & (oc < OUT_C)[None, None, :],
        other=float("-inf"))


    ih = oh * STRIDE_H + 1
    iw = ow * STRIDE_W + 1
    x_2_2 = tl.load(
        x_base + ih[:, None, None] * 7168 + iw[None, :, None] * 64
        + oc[None, None, :] * 1,
        mask=((ih >= 0) & (ih < IN_H))[:, None, None] & ((iw >= 0) & (iw < IN_W))[None, :, None]
        & (oc < OUT_C)[None, None, :],
        other=float("-inf"))


    acc = layout_constraint(tl.maximum(tl.maximum(tl.maximum(x_0_0, x_0_1, tl.PropagateNan.ALL), tl.maximum(x_0_2, x_1_0, tl.PropagateNan.ALL), tl.PropagateNan.ALL), tl.maximum(tl.maximum(x_1_1, x_1_2, tl.PropagateNan.ALL), tl.maximum(x_2_0, tl.maximum(x_2_1, x_2_2, tl.PropagateNan.ALL), tl.PropagateNan.ALL), tl.PropagateNan.ALL), tl.PropagateNan.ALL), BlockedLayout([1, 1, 1], [1, 1, 128], [1, 1, 1], [1, 0, 2]))
    idx_h = oh[:, None, None]
    idx_w = ow[None, :, None]
    idx_c = oc[None, None, :]
    mask = (idx_h < OUT_H) & (idx_w < OUT_W) & (idx_c < OUT_C)
    xindex = idx_c + 64*idx_w + 3584*idx_h + 200704*idx_n
    tl.store(out_ptr0 + (tl.broadcast_to(idx_c + 64*idx_w + 3584*idx_h, [BLOCK_H, BLOCK_W, BLOCK_C])), acc, mask)
