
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
triton_meta={'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [802816], "memory": "scratchpad", "sizes": [1, 256, 56, 56], "strides": [802816, 1, 14336, 256]}, {"role": "in", "dtype": "bfloat16", "shape": [131072], "memory": "scratchpad", "sizes": [512, 256, 1, 1], "strides": [1, 512, 131072, 131072]}, {"role": "in", "dtype": "bfloat16", "shape": [458752], "memory": "scratchpad", "sizes": [1, 28, 32, 512], "strides": [458752, 16384, 512, 1]}, {"role": "in", "dtype": "float32", "shape": [512], "memory": "scratchpad", "sizes": [512], "strides": [1]}, {"role": "in", "dtype": "float32", "shape": [512], "memory": "scratchpad", "sizes": [512], "strides": [1]}, {"role": "in", "dtype": "float32", "shape": [512], "memory": "scratchpad", "sizes": [512], "strides": [1]}, {"role": "in", "dtype": "float32", "shape": [512], "memory": "scratchpad", "sizes": [512], "strides": [1]}, {"role": "out", "dtype": "bfloat16", "shape": [458752], "memory": "scratchpad", "sizes": [1, 512, 28, 32], "strides": [458752, 1, 16384, 512]}], "grid": [1, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'signature': {'arg_X': '*bf16', 'arg_W': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr1': '*bf16'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_add_convolution_relu_13', 'backend_hash': '7B807BE7ACF0A972D5DA06C50DFA944B83ED97BF4BAFC58EB26DDED6A4DF6788', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'STEPS': [], 'THEN': [], 'MEAN': False, 'ALLOW_TF32': True, 'OPERANDS': (), 'KERNEL_H': 1, 'KERNEL_W': 1, 'STRIDE_H': 2, 'STRIDE_W': 2, 'PADDING_H': 0, 'PADDING_W': 0, 'IN_CHANNELS': 256, 'IN_WIDTH': 56, 'MIDDLE': 256, 'LANES': 128, 'FIRST_IN': 256, 'FIRST_H': 64, 'FIRST_W': 64, 'FIRST_C': 256, 'BETWEEN': (56, 56, 1, 256), 'ROWS_OUT': 28, 'COLUMNS_OUT': 32, 'TOGETHER': False, 'BLOCK_I': 1, 'BLOCK_H': 32, 'BLOCK_W': 32, 'BLOCK_M': 1024, 'BLOCK_N': 512, 'BLOCK_LAST': 512, 'SLOT': 256, 'ROWS': 1, 'LAST_ROWS': 1, 'TAPS': 1, 'PIECES': 1, 'INNER_FROM': 0, 'INNER_TO': 32, 'BORDER': 0, 'LEFT_BLOCK': 0, 'RIGHT_BLOCK': 0}},

)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_add_convolution_relu_13(arg_X, arg_W, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr1):
    STEPS : tl.constexpr = []
    THEN : tl.constexpr = []
    MEAN : tl.constexpr = False
    ALLOW_TF32 : tl.constexpr = True
    OPERANDS : tl.constexpr = ()
    KERNEL_H : tl.constexpr = 1
    KERNEL_W : tl.constexpr = 1
    STRIDE_H : tl.constexpr = 2
    STRIDE_W : tl.constexpr = 2
    PADDING_H : tl.constexpr = 0
    PADDING_W : tl.constexpr = 0
    IN_CHANNELS : tl.constexpr = 256
    IN_WIDTH : tl.constexpr = 56
    MIDDLE : tl.constexpr = 256
    LANES : tl.constexpr = 128
    FIRST_IN : tl.constexpr = 256
    FIRST_H : tl.constexpr = 64
    FIRST_W : tl.constexpr = 64
    FIRST_C : tl.constexpr = 256
    BETWEEN : tl.constexpr = (56, 56, 1, 256)
    ROWS_OUT : tl.constexpr = 28
    COLUMNS_OUT : tl.constexpr = 32
    TOGETHER : tl.constexpr = False
    BLOCK_I : tl.constexpr = 1
    BLOCK_H : tl.constexpr = 32
    BLOCK_W : tl.constexpr = 32
    BLOCK_M : tl.constexpr = 1024
    BLOCK_N : tl.constexpr = 512
    BLOCK_LAST : tl.constexpr = 512
    SLOT : tl.constexpr = 256
    ROWS : tl.constexpr = 1
    LAST_ROWS : tl.constexpr = 1
    TAPS : tl.constexpr = 1
    PIECES : tl.constexpr = 1
    INNER_FROM : tl.constexpr = 0
    INNER_TO : tl.constexpr = 32
    BORDER : tl.constexpr = 0
    LEFT_BLOCK : tl.constexpr = 0
    RIGHT_BLOCK : tl.constexpr = 0
    INDEX_DTYPE : tl.constexpr = tl.int32
    X = arg_X
    W = arg_W

    OUT_N = 1
    OUT_H = 28
    OUT_W = 32
    OUT_C = 512
    IN_H = 56
    stride_xn = 802816
    stride_xh = 14336
    stride_xw = 256
    stride_wc_out = 1
    stride_wc = 512
    stride_wh = 131072

    programs_h = tl.cdiv(OUT_H, PIECES * BLOCK_H)
    tile = tl.program_id(0).to(INDEX_DTYPE)
    on = tile // programs_h
    first = (tile % programs_h) * (PIECES * BLOCK_H)
    ow = tl.arange(0, BLOCK_W)
    oc = tl.program_id(1).to(INDEX_DTYPE) * BLOCK_N + tl.arange(0, BLOCK_N)
    at = tl.arange(0, SLOT)
    iw = ow * STRIDE_W - PADDING_W







    w_0 = tl.load(
        W + 0 * stride_wh + 0 * 131072 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < OUT_C)[None, :], other=0.0)





    idx_n = on
    idx_w = ow[None, :, None]

    idx_c = oc[None, None, :]

    tmp2 = tl.load(in_ptr3 + (idx_c), (idx_c < 512), eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr4 + (idx_c), (idx_c < 512), eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr5 + (idx_c), (idx_c < 512), eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr6 + (idx_c), (idx_c < 512), eviction_policy='evict_last')

    for piece in tl.static_range(PIECES):
        oh = first + piece * BLOCK_H + tl.arange(0, BLOCK_H)
        ih = oh * STRIDE_H - PADDING_H


        x_0 = tl.load(
            X + on * stride_xn + (ih + 0)[:, None, None] * stride_xh
            + (iw + 0)[None, :, None] * stride_xw + at[None, None, :],
            mask=(on < OUT_N)
            & ((ih + 0 >= 0) & (ih + 0 < IN_H) & (oh < OUT_H))[:, None, None]
            & ((iw + 0 >= 0) & (iw + 0 < IN_WIDTH) & (ow < OUT_W))[None, :, None]
            & (at < IN_CHANNELS)[None, None, :],
            other=0.0).reshape(BLOCK_M, SLOT)


        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        acc = tl.dot(x_0, w_0.to(x_0.dtype), acc, allow_tf32=ALLOW_TF32)


        acc = layout_constraint(acc.reshape(BLOCK_H, BLOCK_W, BLOCK_N), BlockedLayout(
            [1, 1, 1], [1, 1, 128], [1, 1, 1],
            [1, 0, 2]))


        idx_h = oh[:, None, None]
        mask = (idx_n < OUT_N) & (idx_h < OUT_H) & (idx_w < OUT_W) & (idx_c < OUT_C)

        xindex = idx_c + 512*idx_w + 16384*idx_h + 458752*idx_n
        tmp0 = tl.load(in_ptr2 + (tl.broadcast_to(xindex, [BLOCK_H, BLOCK_W, BLOCK_N])), mask, eviction_policy='evict_last').to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp3 = tmp1 * tmp2
        tmp5 = tmp3 + tmp4
        tmp6 = tmp5.to(tl.float32)
        tmp7 = acc.to(tl.float32)
        tmp9 = tmp7 * tmp8
        tmp11 = tmp9 + tmp10
        tmp12 = tmp11.to(tl.float32)
        tmp13 = tmp6 + tmp12
        tmp14 = tl.full([1], 0, tl.int32)
        tmp15 = tl.maximum(tmp14, tmp13, tl.PropagateNan.ALL)
        tl.store(out_ptr1 + (tl.broadcast_to(xindex, [BLOCK_H, BLOCK_W, BLOCK_N])), tmp15, mask)
