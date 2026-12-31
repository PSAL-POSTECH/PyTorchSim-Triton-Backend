
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'XBLOCK': 2048},
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'in_ptr4': '*bf16', 'in_ptr5': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': False, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "inout", "dtype": "float32", "shape": [2048], "memory": "scratchpad", "sizes": [2048], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [2048], "memory": "scratchpad", "sizes": [2048], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [2048], "memory": "scratchpad", "sizes": [2048], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [2048], "memory": "scratchpad", "sizes": [2048], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [2048], "memory": "scratchpad", "sizes": [2048], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [100352], "memory": "scratchpad", "sizes": [49, 2048], "strides": [2048, 1]}, {"role": "in", "dtype": "bfloat16", "shape": [100352], "memory": "scratchpad", "sizes": [1, 2048, 7, 7], "strides": [100352, 1, 14336, 2048]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"xnumel": 2048, "r0_numel": 49}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__native_batch_norm_legit_no_training_add_convolution_mean_relu_35', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': 'F561F6E0FB4FCB89D9E127DBC59C43854E084A12AD1F0E9CE0EE999303D961B6', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__native_batch_norm_legit_no_training_add_convolution_mean_relu_35(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 2048
    r0_numel = 49
    R0_BLOCK: tl.constexpr = 64
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = 0
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    x0 = xindex
    r0_1 = r0_index
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (x0), None).to(tl.float32)
    tmp8 = tl.load(in_ptr2 + (x0), None).to(tl.float32)
    tmp10 = tl.load(in_ptr3 + (x0), None).to(tl.float32)
    tmp14 = tl.load(in_ptr4 + (x0 + 2048*r0_1), r0_mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
    tmp24 = tl.load(in_ptr5 + (x0 + 2048*r0_1), r0_mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tl.full([1, 1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp1 * tmp6
    tmp9 = tmp8.to(tl.float32)
    tmp11 = tmp10.to(tl.float32)
    tmp12 = tmp11 * tmp7
    tmp13 = tmp9 - tmp12
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tmp15 * tmp7
    tmp17 = tmp16 + tmp13
    tmp18 = tmp17.to(tl.bfloat16)
    tmp19 = tmp18.to(tl.float32)
    tmp20 = tmp19.to(tl.bfloat16)
    tmp21 = tmp20.to(tl.float32)
    tmp22 = tmp21.to(tl.bfloat16)
    tmp23 = tmp22.to(tl.float32)
    tmp25 = tmp24.to(tl.bfloat16)
    tmp26 = tmp25.to(tl.float32)
    tmp27 = tmp23 + tmp26
    tmp28 = tmp27.to(tl.bfloat16)
    tmp29 = tmp28.to(tl.float32)
    tmp30 = tmp29.to(tl.bfloat16)
    tmp31 = tmp30.to(tl.float32)
    tmp32 = tl.full([1, 1], 0, tl.int32)
    tmp33 = tl.maximum(tmp32, tmp31, tl.PropagateNan.ALL)
    tmp34 = tmp33.to(tl.bfloat16)
    tmp35 = tmp34.to(tl.float32)
    tmp36 = tmp35.to(tl.bfloat16)
    tmp37 = tmp36.to(tl.float32)
    tmp38 = tmp37.to(tl.float32)
    tmp39 = tl.broadcast_to(tmp38, [XBLOCK, R0_BLOCK])
    tmp41 = tl.where(r0_mask, tmp39, 0)
    tmp42 = tl.sum(tmp41, 1)[:, None].to(tl.float32)
    tl.store(in_out_ptr0 + (x0), tmp42, None)
