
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
triton_meta={'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [200704], "memory": "scratchpad", "sizes": [8, 512, 7, 7], "strides": [512, 1, 28672, 4096]}, {"role": "in", "dtype": "bfloat16", "shape": [2359296], "memory": "scratchpad", "sizes": [512, 512, 3, 3], "strides": [1, 512, 786432, 262144]}, {"role": "in", "dtype": "float32", "shape": [512], "memory": "scratchpad", "sizes": [512], "strides": [1]}, {"role": "in", "dtype": "float32", "shape": [512], "memory": "scratchpad", "sizes": [512], "strides": [1]}, {"role": "in", "dtype": "float32", "shape": [2048], "memory": "scratchpad", "sizes": [2048], "strides": [1]}, {"role": "in", "dtype": "float32", "shape": [2048], "memory": "scratchpad", "sizes": [2048], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [802816], "memory": "scratchpad", "sizes": [8, 2048, 7, 7], "strides": [2048, 1, 114688, 16384]}, {"role": "in", "dtype": "bfloat16", "shape": [1048576], "memory": "scratchpad", "sizes": [2048, 512, 1, 1], "strides": [1, 2048, 1048576, 1048576]}, {"role": "out", "dtype": "bfloat16", "shape": [16384], "memory": "scratchpad", "sizes": [8, 2048, 1, 1], "strides": [2048, 1, 16384, 16384]}], "grid": [1, 1, 1], "grid_rule": true, "parallel_axes": ["z", "y", "x"], "extra": {"scalar_values": {}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'signature': {'arg_X': '*bf16', 'arg_W': '*bf16', 'arg_V0': '*fp32', 'arg_V1': '*fp32', 'arg_B0': '*fp32', 'arg_B1': '*fp32', 'arg_R0': '*bf16', 'arg_LAST': '*bf16', 'out_ptr1': '*bf16'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}], 'enable_fp_fusion': True},
inductor_meta={'kernel_name': 'triton_tem_fused__native_batch_norm_legit_no_training_convolution_mean_relu_28', 'backend_hash': '7B807BE7ACF0A972D5DA06C50DFA944B83ED97BF4BAFC58EB26DDED6A4DF6788', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False, 'grid_type': 'FixedGrid', 'fixed_grid': ['_grid_0', '_grid_1', '_grid_2'], 'extra_launcher_args': ['_grid_0', '_grid_1', '_grid_2'], 'config_args': {'STEPS': ['acc * v_0', 'acc + v_1', 'tl.maximum(acc, 0.0, tl.PropagateNan.ALL)'], 'THEN': ['acc * b_0', 'acc + b_1', 'acc + r_0', 'tl.maximum(acc, 0.0, tl.PropagateNan.ALL)'], 'MEAN': True, 'ALLOW_TF32': True, 'OPERANDS': ('V0', 'V1', 'B0', 'B1', 'R0', 'LAST'), 'KERNEL_H': 3, 'KERNEL_W': 3, 'STRIDE_H': 1, 'STRIDE_W': 1, 'PADDING_H': 1, 'PADDING_W': 1, 'IN_CHANNELS': 512, 'IN_WIDTH': 7, 'MIDDLE': 512, 'LANES': 128, 'FIRST_IN': 512, 'FIRST_H': 8, 'FIRST_W': 8, 'FIRST_C': 512, 'BETWEEN': (7, 7, 8, 512), 'ROWS_OUT': 7, 'COLUMNS_OUT': 7, 'TOGETHER': True, 'BLOCK_I': 8, 'BLOCK_H': 8, 'BLOCK_W': 8, 'BLOCK_M': 512, 'BLOCK_N': 512, 'BLOCK_LAST': 2048, 'SLOT': 512, 'ROWS': 1, 'LAST_ROWS': 1, 'TAPS': 9, 'PIECES': 1, 'INNER_FROM': 0, 'INNER_TO': 7, 'BORDER': 0, 'LEFT_BLOCK': 0, 'RIGHT_BLOCK': 0}},

)
@triton.jit
def triton_tem_fused__native_batch_norm_legit_no_training_convolution_mean_relu_28(arg_X, arg_W, arg_V0, arg_V1, arg_B0, arg_B1, arg_R0, arg_LAST, out_ptr1):
    STEPS : tl.constexpr = ['acc * v_0', 'acc + v_1', 'tl.maximum(acc, 0.0, tl.PropagateNan.ALL)']
    THEN : tl.constexpr = ['acc * b_0', 'acc + b_1', 'acc + r_0', 'tl.maximum(acc, 0.0, tl.PropagateNan.ALL)']
    MEAN : tl.constexpr = True
    ALLOW_TF32 : tl.constexpr = True
    OPERANDS : tl.constexpr = ('V0', 'V1', 'B0', 'B1', 'R0', 'LAST')
    KERNEL_H : tl.constexpr = 3
    KERNEL_W : tl.constexpr = 3
    STRIDE_H : tl.constexpr = 1
    STRIDE_W : tl.constexpr = 1
    PADDING_H : tl.constexpr = 1
    PADDING_W : tl.constexpr = 1
    IN_CHANNELS : tl.constexpr = 512
    IN_WIDTH : tl.constexpr = 7
    MIDDLE : tl.constexpr = 512
    LANES : tl.constexpr = 128
    FIRST_IN : tl.constexpr = 512
    FIRST_H : tl.constexpr = 8
    FIRST_W : tl.constexpr = 8
    FIRST_C : tl.constexpr = 512
    BETWEEN : tl.constexpr = (7, 7, 8, 512)
    ROWS_OUT : tl.constexpr = 7
    COLUMNS_OUT : tl.constexpr = 7
    TOGETHER : tl.constexpr = True
    BLOCK_I : tl.constexpr = 8
    BLOCK_H : tl.constexpr = 8
    BLOCK_W : tl.constexpr = 8
    BLOCK_M : tl.constexpr = 512
    BLOCK_N : tl.constexpr = 512
    BLOCK_LAST : tl.constexpr = 2048
    SLOT : tl.constexpr = 512
    ROWS : tl.constexpr = 1
    LAST_ROWS : tl.constexpr = 1
    TAPS : tl.constexpr = 9
    PIECES : tl.constexpr = 1
    INNER_FROM : tl.constexpr = 0
    INNER_TO : tl.constexpr = 7
    BORDER : tl.constexpr = 0
    LEFT_BLOCK : tl.constexpr = 0
    RIGHT_BLOCK : tl.constexpr = 0
    INDEX_DTYPE : tl.constexpr = tl.int32
    X = arg_X
    W = arg_W
    V0 = arg_V0
    V1 = arg_V1
    B0 = arg_B0
    B1 = arg_B1
    R0 = arg_R0
    LAST = arg_LAST

    OUT_N = 8
    OUT_H = 7
    OUT_W = 7
    OUT_C = 2048
    IN_H = 7
    stride_xn = 512
    stride_xh = 28672
    stride_xw = 4096
    stride_wc_out = 1
    stride_wc = 512
    stride_wh = 786432

    programs_h = tl.cdiv(OUT_H, PIECES * BLOCK_H)
    tile = tl.program_id(0).to(INDEX_DTYPE)
    on = (tile // programs_h) * BLOCK_I + tl.arange(0, BLOCK_I)
    first = (tile % programs_h) * (PIECES * BLOCK_H)
    ow = tl.arange(0, BLOCK_W)
    oc = tl.program_id(1).to(INDEX_DTYPE) * BLOCK_N + tl.arange(0, BLOCK_N)
    at = tl.arange(0, SLOT)
    iw = ow * STRIDE_W - PADDING_W







    w_0 = tl.load(
        W + 0 * stride_wh + 0 * 262144 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < MIDDLE)[None, :], other=0.0)

    w_1 = tl.load(
        W + 0 * stride_wh + 1 * 262144 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < MIDDLE)[None, :], other=0.0)

    w_2 = tl.load(
        W + 0 * stride_wh + 2 * 262144 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < MIDDLE)[None, :], other=0.0)



    w_3 = tl.load(
        W + 1 * stride_wh + 0 * 262144 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < MIDDLE)[None, :], other=0.0)

    w_4 = tl.load(
        W + 1 * stride_wh + 1 * 262144 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < MIDDLE)[None, :], other=0.0)

    w_5 = tl.load(
        W + 1 * stride_wh + 2 * 262144 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < MIDDLE)[None, :], other=0.0)



    w_6 = tl.load(
        W + 2 * stride_wh + 0 * 262144 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < MIDDLE)[None, :], other=0.0)

    w_7 = tl.load(
        W + 2 * stride_wh + 1 * 262144 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < MIDDLE)[None, :], other=0.0)

    w_8 = tl.load(
        W + 2 * stride_wh + 2 * 262144 + at[:, None] * stride_wc + oc[None, :] * stride_wc_out,
        mask=(at < IN_CHANNELS)[:, None] & (oc < MIDDLE)[None, :], other=0.0)




    v_0 = tl.load(V0 + oc, mask=oc < MIDDLE, other=0.0)[None, None, None, :]

    v_1 = tl.load(V1 + oc, mask=oc < MIDDLE, other=0.0)[None, None, None, :]


    last = tl.arange(0, BLOCK_LAST)
    w_last = tl.load(LAST + oc[:, None] * 2048 + last[None, :] * 1,
                     mask=(oc < MIDDLE)[:, None] & (last < OUT_C)[None, :], other=0.0)

    idx_n = on[None, None, :, None]
    idx_w = ow[None, :, None, None]

    idx_c = last[None, None, None, :]


    b_0 = tl.load(B0 + last, mask=last < OUT_C, other=0.0)[None, None, None, :]

    b_1 = tl.load(B1 + last, mask=last < OUT_C, other=0.0)[None, None, None, :]

    total = tl.zeros((BLOCK_I, BLOCK_LAST,), dtype=tl.float32)

    for piece in tl.static_range(PIECES):
        oh = first + piece * BLOCK_H + tl.arange(0, BLOCK_H)
        ih = oh * STRIDE_H - PADDING_H


        x_0 = tl.load(
            X + on[None, None, :, None] * stride_xn + (ih + 0)[:, None, None, None] * stride_xh
            + (iw + 0)[None, :, None, None] * stride_xw + at[None, None, None, :],
            mask=(on < OUT_N)[None, None, :, None]
            & ((ih + 0 >= 0) & (ih + 0 < IN_H) & (oh < OUT_H))[:, None, None, None]
            & ((iw + 0 >= 0) & (iw + 0 < IN_WIDTH) & (ow < OUT_W))[None, :, None, None]
            & (at < IN_CHANNELS)[None, None, None, :],
            other=0.0).reshape(BLOCK_M, SLOT)

        x_1 = tl.load(
            X + on[None, None, :, None] * stride_xn + (ih + 0)[:, None, None, None] * stride_xh
            + (iw + 1)[None, :, None, None] * stride_xw + at[None, None, None, :],
            mask=(on < OUT_N)[None, None, :, None]
            & ((ih + 0 >= 0) & (ih + 0 < IN_H) & (oh < OUT_H))[:, None, None, None]
            & ((iw + 1 >= 0) & (iw + 1 < IN_WIDTH) & (ow < OUT_W))[None, :, None, None]
            & (at < IN_CHANNELS)[None, None, None, :],
            other=0.0).reshape(BLOCK_M, SLOT)

        x_2 = tl.load(
            X + on[None, None, :, None] * stride_xn + (ih + 0)[:, None, None, None] * stride_xh
            + (iw + 2)[None, :, None, None] * stride_xw + at[None, None, None, :],
            mask=(on < OUT_N)[None, None, :, None]
            & ((ih + 0 >= 0) & (ih + 0 < IN_H) & (oh < OUT_H))[:, None, None, None]
            & ((iw + 2 >= 0) & (iw + 2 < IN_WIDTH) & (ow < OUT_W))[None, :, None, None]
            & (at < IN_CHANNELS)[None, None, None, :],
            other=0.0).reshape(BLOCK_M, SLOT)



        x_3 = tl.load(
            X + on[None, None, :, None] * stride_xn + (ih + 1)[:, None, None, None] * stride_xh
            + (iw + 0)[None, :, None, None] * stride_xw + at[None, None, None, :],
            mask=(on < OUT_N)[None, None, :, None]
            & ((ih + 1 >= 0) & (ih + 1 < IN_H) & (oh < OUT_H))[:, None, None, None]
            & ((iw + 0 >= 0) & (iw + 0 < IN_WIDTH) & (ow < OUT_W))[None, :, None, None]
            & (at < IN_CHANNELS)[None, None, None, :],
            other=0.0).reshape(BLOCK_M, SLOT)

        x_4 = tl.load(
            X + on[None, None, :, None] * stride_xn + (ih + 1)[:, None, None, None] * stride_xh
            + (iw + 1)[None, :, None, None] * stride_xw + at[None, None, None, :],
            mask=(on < OUT_N)[None, None, :, None]
            & ((ih + 1 >= 0) & (ih + 1 < IN_H) & (oh < OUT_H))[:, None, None, None]
            & ((iw + 1 >= 0) & (iw + 1 < IN_WIDTH) & (ow < OUT_W))[None, :, None, None]
            & (at < IN_CHANNELS)[None, None, None, :],
            other=0.0).reshape(BLOCK_M, SLOT)

        x_5 = tl.load(
            X + on[None, None, :, None] * stride_xn + (ih + 1)[:, None, None, None] * stride_xh
            + (iw + 2)[None, :, None, None] * stride_xw + at[None, None, None, :],
            mask=(on < OUT_N)[None, None, :, None]
            & ((ih + 1 >= 0) & (ih + 1 < IN_H) & (oh < OUT_H))[:, None, None, None]
            & ((iw + 2 >= 0) & (iw + 2 < IN_WIDTH) & (ow < OUT_W))[None, :, None, None]
            & (at < IN_CHANNELS)[None, None, None, :],
            other=0.0).reshape(BLOCK_M, SLOT)



        x_6 = tl.load(
            X + on[None, None, :, None] * stride_xn + (ih + 2)[:, None, None, None] * stride_xh
            + (iw + 0)[None, :, None, None] * stride_xw + at[None, None, None, :],
            mask=(on < OUT_N)[None, None, :, None]
            & ((ih + 2 >= 0) & (ih + 2 < IN_H) & (oh < OUT_H))[:, None, None, None]
            & ((iw + 0 >= 0) & (iw + 0 < IN_WIDTH) & (ow < OUT_W))[None, :, None, None]
            & (at < IN_CHANNELS)[None, None, None, :],
            other=0.0).reshape(BLOCK_M, SLOT)

        x_7 = tl.load(
            X + on[None, None, :, None] * stride_xn + (ih + 2)[:, None, None, None] * stride_xh
            + (iw + 1)[None, :, None, None] * stride_xw + at[None, None, None, :],
            mask=(on < OUT_N)[None, None, :, None]
            & ((ih + 2 >= 0) & (ih + 2 < IN_H) & (oh < OUT_H))[:, None, None, None]
            & ((iw + 1 >= 0) & (iw + 1 < IN_WIDTH) & (ow < OUT_W))[None, :, None, None]
            & (at < IN_CHANNELS)[None, None, None, :],
            other=0.0).reshape(BLOCK_M, SLOT)

        x_8 = tl.load(
            X + on[None, None, :, None] * stride_xn + (ih + 2)[:, None, None, None] * stride_xh
            + (iw + 2)[None, :, None, None] * stride_xw + at[None, None, None, :],
            mask=(on < OUT_N)[None, None, :, None]
            & ((ih + 2 >= 0) & (ih + 2 < IN_H) & (oh < OUT_H))[:, None, None, None]
            & ((iw + 2 >= 0) & (iw + 2 < IN_WIDTH) & (ow < OUT_W))[None, :, None, None]
            & (at < IN_CHANNELS)[None, None, None, :],
            other=0.0).reshape(BLOCK_M, SLOT)


        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        acc = tl.dot(x_0, w_0.to(x_0.dtype), acc, allow_tf32=ALLOW_TF32)

        acc = tl.dot(x_1, w_1.to(x_1.dtype), acc, allow_tf32=ALLOW_TF32)

        acc = tl.dot(x_2, w_2.to(x_2.dtype), acc, allow_tf32=ALLOW_TF32)

        acc = tl.dot(x_3, w_3.to(x_3.dtype), acc, allow_tf32=ALLOW_TF32)

        acc = tl.dot(x_4, w_4.to(x_4.dtype), acc, allow_tf32=ALLOW_TF32)

        acc = tl.dot(x_5, w_5.to(x_5.dtype), acc, allow_tf32=ALLOW_TF32)

        acc = tl.dot(x_6, w_6.to(x_6.dtype), acc, allow_tf32=ALLOW_TF32)

        acc = tl.dot(x_7, w_7.to(x_7.dtype), acc, allow_tf32=ALLOW_TF32)

        acc = tl.dot(x_8, w_8.to(x_8.dtype), acc, allow_tf32=ALLOW_TF32)


        acc = layout_constraint(acc.reshape(BLOCK_H, BLOCK_W, BLOCK_I, BLOCK_N), BlockedLayout(
            [1, 1, 1, 1], [1, 1, 1, 128], [1, 1, 1, 1],
            [2, 1, 0, 3]))



        acc = acc * v_0

        acc = acc + v_1

        acc = tl.maximum(acc, 0.0, tl.PropagateNan.ALL)

        acc = tl.dot(acc.to(w_last.dtype).reshape(BLOCK_M, BLOCK_N), w_last, allow_tf32=ALLOW_TF32)

        acc = layout_constraint(acc.reshape(BLOCK_H, BLOCK_W, BLOCK_I, BLOCK_LAST), BlockedLayout(
            [1, 1, 1, 1], [1, 1, 1, 128], [1, 1, 1, 1],
            [2, 1, 0, 3]))


        idx_h = oh[:, None, None, None]
        mask = (idx_n < OUT_N) & (idx_h < OUT_H) & (idx_w < OUT_W) & (idx_c < OUT_C)


        r_0 = tl.load(R0 + idx_n * 2048 + idx_h * 114688
                                    + idx_w * 16384 + idx_c, mask=mask, other=0.0).to(tl.float32)


        acc = acc * b_0

        acc = acc + b_1

        acc = acc + r_0

        acc = tl.maximum(acc, 0.0, tl.PropagateNan.ALL)

        total = total + tl.sum(tl.where(mask, acc, 0.0).reshape(BLOCK_H * BLOCK_W, BLOCK_I, BLOCK_LAST), 0)
    idx_n, idx_c = on[:, None], last[None, :]
    mask = (idx_n < OUT_N) & (idx_c < OUT_C)
    xindex = idx_c + 2048*idx_n + 32768*0
    tmp0 = tl.full([1], 0.02040816326530612, tl.float32)
    tmp1 = total * tmp0
    tmp2 = tmp1.to(tl.float32)
    tl.store(out_ptr1 + (tl.broadcast_to(xindex, [BLOCK_I, BLOCK_LAST])), tmp2, mask)
