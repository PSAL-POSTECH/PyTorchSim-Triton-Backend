
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'XBLOCK': 1024, 'YBLOCK': 128},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*i64', 'in_ptr2': '*i64', 'in_ptr3': '*i64', 'in_ptr4': '*bf16', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*bf16', 'in_ptr8': '*bf16', 'out_ptr1': '*bf16', 'ynumel': 'i32', 'xnumel': 'i32', 'r0_numel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "int64", "shape": [32768], "memory": "dram", "sizes": [4096, 8], "strides": [8, 1]}, {"role": "in", "dtype": "int64", "shape": [128], "memory": "dram", "sizes": [128], "strides": [1]}, {"role": "in", "dtype": "int64", "shape": [128], "memory": "dram", "sizes": [128], "strides": [1]}, {"role": "in", "dtype": "int64", "shape": [32768], "memory": "dram", "sizes": [32768], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [67108864], "memory": "dram", "sizes": [32768, 2048], "strides": [2048, 1]}, {"role": "in", "dtype": "float32", "shape": [32768], "memory": "dram", "sizes": [4096, 8], "strides": [8, 1]}, {"role": "in", "dtype": "float32", "shape": [4096], "memory": "scratchpad", "sizes": [4096, 1], "strides": [1, 4096]}, {"role": "in", "dtype": "bfloat16", "shape": [8388608], "memory": "dram", "sizes": [4096, 2048], "strides": [2048, 1]}, {"role": "in", "dtype": "bfloat16", "shape": [8388608], "memory": "scratchpad", "sizes": [4096, 2048], "strides": [2048, 1]}, {"role": "out", "dtype": "bfloat16", "shape": [8388608], "memory": "dram", "sizes": [4096, 2048], "strides": [2048, 1]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"ynumel": 4096, "xnumel": 2048, "r0_numel": 8}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__to_copy_add_div_index_select_mul_sub_sum_unsqueeze_view_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '5DB9D83003877240C79D6D40BC0726A39846C73AADEE7CB46E215B9247442CFB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__to_copy_add_div_index_select_mul_sub_sum_unsqueeze_view_20(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr1, ynumel, xnumel, r0_numel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 4096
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
            tmp20 = tl.load(in_ptr5 + (r0_2 + 8*y0), r0_mask, eviction_policy='evict_last', other=0.0)
            tmp21 = tl.load(in_ptr6 + (y0), None, eviction_policy='evict_last')
            tmp30 = tl.load(in_ptr7 + (x1 + 2048*y0), None).to(tl.float32)
            tmp31 = tl.load(in_ptr8 + (x1 + 2048*y0), None).to(tl.float32)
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
            tmp13 = (tl.full([1, 1, 1], 32768, tl.int32)).to(tl.int32)
            tmp14 = tmp12 + tmp13
            tmp15 = tmp12 < 0
            tmp16 = tl.where(tmp15, tmp14, tmp12)
            tl.device_assert(((0 <= tmp16) & (tmp16 < 32768)) | ~(r0_mask), "index out of bounds: 0 <= tmp16 < 32768")
            tmp18 = tl.load(in_ptr4 + (x1 + 2048*tmp16), r0_mask, eviction_policy='evict_first').to(tl.float32)
            tmp19 = tmp18.to(tl.float32)
            tmp22 = (tmp20 / tmp21)
            tmp23 = tmp22.to(tl.float32)
            tmp24 = tmp23.to(tl.float32)
            tmp25 = tmp19 * tmp24
            tmp26 = tl.broadcast_to(tmp25, [YBLOCK, XBLOCK, R0_BLOCK])
            tmp28 = tl.where(r0_mask, tmp26, 0)
            tmp29 = tl.sum(tmp28, 2)[:, :, None].to(tl.float32)
            tmp32 = tmp30 + tmp31
            tmp33 = tmp29.to(tl.float32)
            tmp34 = tmp32 + tmp33
            tl.store(out_ptr1 + (x1 + 2048*y0), tmp34, None)
