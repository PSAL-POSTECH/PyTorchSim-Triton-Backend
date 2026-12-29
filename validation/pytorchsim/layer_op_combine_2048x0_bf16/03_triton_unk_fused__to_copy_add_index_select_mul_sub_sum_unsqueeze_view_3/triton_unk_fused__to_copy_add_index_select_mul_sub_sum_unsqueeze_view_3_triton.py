
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'XBLOCK': 1024, 'YBLOCK': 128},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*i64', 'in_ptr2': '*i64', 'in_ptr3': '*i64', 'in_ptr4': '*bf16', 'in_ptr5': '*bf16', 'out_ptr1': '*bf16', 'ynumel': 'i32', 'xnumel': 'i32', 'r0_numel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "int64", "shape": [16384], "memory": "dram", "sizes": [2048, 8], "strides": [8, 1]}, {"role": "in", "dtype": "int64", "shape": [128], "memory": "dram", "sizes": [128], "strides": [1]}, {"role": "in", "dtype": "int64", "shape": [128], "memory": "dram", "sizes": [128], "strides": [1]}, {"role": "in", "dtype": "int64", "shape": [16384], "memory": "dram", "sizes": [16384], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [33554432], "memory": "dram", "sizes": [16384, 2048], "strides": [2048, 1]}, {"role": "in", "dtype": "bfloat16", "shape": [16384], "memory": "dram", "sizes": [2048, 8], "strides": [8, 1]}, {"role": "out", "dtype": "bfloat16", "shape": [4194304], "memory": "dram", "sizes": [2048, 2048], "strides": [2048, 1]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"ynumel": 2048, "xnumel": 2048, "r0_numel": 8}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__to_copy_add_index_select_mul_sub_sum_unsqueeze_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '27097FCD86E4C8E2CF73E52FC7C18D75AD035859D389322D34D0E39D1B402EB2', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__to_copy_add_index_select_mul_sub_sum_unsqueeze_view_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1, ynumel, xnumel, r0_numel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 2048
    xnumel = 2048
    r0_numel = 8
    R0_BLOCK: tl.constexpr = 8
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    for yoffset in range(0, ynumel, YBLOCK):
        yindex = yoffset + tl.arange(0, YBLOCK)[:, None, None]
        ymask = tl.full([YBLOCK], True, tl.int1)[:, None, None]
        for xoffset in range(0, xnumel, XBLOCK):
            xindex = xoffset + tl.arange(0, XBLOCK)[None, :, None]
            xmask = tl.full([XBLOCK], True, tl.int1)[None, :, None]
            r0_index = tl.arange(0, R0_BLOCK)[None, None, :]
            r0_offset = 0
            r0_mask = r0_index < r0_numel
            roffset = r0_offset
            rindex = r0_index
            r0_2 = r0_index
            y0 = yindex
            x1 = xindex
            tmp0 = tl.load(in_ptr0 + (r0_2 + 8*y0), r0_mask, eviction_policy='evict_last', other=0.0)
            tmp9 = tl.load(in_ptr3 + (r0_2 + 8*y0), r0_mask, eviction_policy='evict_last', other=0.0)
            tmp20 = tl.load(in_ptr5 + (r0_2 + 8*y0), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
            tmp1 = (tl.full([1, 1, 1], 128, tl.int32)).to(tl.int32)
            tmp2 = tmp0 + tmp1
            tmp3 = tmp0 < 0
            tmp4 = tl.where(tmp3, tmp2, tmp0)
            tl.device_assert(((0 <= tmp4) & (tmp4 < 128)) | ~(r0_mask), "index out of bounds: 0 <= tmp4 < 128")
            tmp6 = tl.load(in_ptr1 + (tmp4), r0_mask, eviction_policy='evict_last')
            tmp7 = tl.load(in_ptr2 + (tmp4), r0_mask, eviction_policy='evict_last')
            tmp8 = tmp6 - tmp7
            tmp10 = tl.full([1, 1, 1], 1, tl.int64)
            tmp11 = tmp9 - tmp10
            tmp12 = tmp8 + tmp11
            tmp13 = (tl.full([1, 1, 1], 16384, tl.int32)).to(tl.int32)
            tmp14 = tmp12 + tmp13
            tmp15 = tmp12 < 0
            tmp16 = tl.where(tmp15, tmp14, tmp12)
            tl.device_assert(((0 <= tmp16) & (tmp16 < 16384)) | ~(r0_mask), "index out of bounds: 0 <= tmp16 < 16384")
            tmp18 = tl.load(in_ptr4 + (x1 + 2048*tmp16), r0_mask, eviction_policy='evict_first').to(tl.float32)
            tmp19 = tmp18.to(tl.float32)
            tmp21 = tmp20.to(tl.float32)
            tmp22 = tmp19 * tmp21
            tmp23 = tl.broadcast_to(tmp22, [YBLOCK, XBLOCK, R0_BLOCK])
            tmp25 = tl.where(r0_mask, tmp23, 0)
            tmp26 = tl.sum(tmp25, 2)[:, :, None].to(tl.float32)
            tmp27 = tmp26.to(tl.float32)
            tl.store(out_ptr1 + (x1 + 2048*y0), tmp27, None)
