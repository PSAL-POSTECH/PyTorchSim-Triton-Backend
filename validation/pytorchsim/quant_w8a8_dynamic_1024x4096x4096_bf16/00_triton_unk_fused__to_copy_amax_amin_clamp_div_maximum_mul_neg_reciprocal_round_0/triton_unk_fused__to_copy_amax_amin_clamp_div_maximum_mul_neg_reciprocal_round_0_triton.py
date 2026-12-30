
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'XBLOCK': 256},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'out_ptr1': '*bf16', 'out_ptr2': '*i8', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [4194304], "memory": "dram", "sizes": [1024, 4096], "strides": [4096, 1]}, {"role": "out", "dtype": "bfloat16", "shape": [1024], "memory": "scratchpad", "sizes": [1024, 1], "strides": [1, 1024]}, {"role": "out", "dtype": "bfloat16", "shape": [1024], "memory": "scratchpad", "sizes": [1024, 1], "strides": [1, 1024]}, {"role": "out", "dtype": "int8", "shape": [4194304], "memory": "scratchpad", "sizes": [1024, 4096], "strides": [4096, 1]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"xnumel": 1024, "r0_numel": 4096}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__to_copy_amax_amin_clamp_div_maximum_mul_neg_reciprocal_round_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 2, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '49C524AE5B479FD3682E9CF3E35D4F49351609F2DBD5DD93AAEA23ACCF4B0B07', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__to_copy_amax_amin_clamp_div_maximum_mul_neg_reciprocal_round_0(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
    r0_numel = 4096
    R0_BLOCK: tl.constexpr = 4096
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    for xoffset in range(0, xnumel, XBLOCK):
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
        r0_index = tl.arange(0, R0_BLOCK)[None, :]
        r0_offset = 0
        r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        x0 = xindex
        tmp0 = tl.load(in_ptr0 + (r0_1 + 4096*x0), None, eviction_policy='evict_first').to(tl.float32)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = triton_helpers.min2(tmp1, 1)[:, None].to(tl.float32)
        tmp5 = triton_helpers.max2(tmp1, 1)[:, None].to(tl.float32)
        tmp6 = tmp0.to(tl.float32)
        tmp7 = tmp3.to(tl.float32)
        tmp8 = tl.full([1, 1], 0.0, tl.float32)
        tmp9 = tl.minimum(tmp7, tmp8, tl.PropagateNan.ALL)
        tmp10 = tmp9.to(tl.float32)
        tmp11 = -tmp10
        tmp12 = tmp5.to(tl.float32)
        tmp13 = tl.maximum(tmp12, tmp8, tl.PropagateNan.ALL)
        tmp14 = tmp13.to(tl.float32)
        tmp15 = tl.maximum(tmp11, tmp14, tl.PropagateNan.ALL)
        tmp16 = tl.full([1, 1], 0.00784313725490196, tl.float32)
        tmp17 = tmp15 * tmp16
        tmp18 = tmp17.to(tl.float32)
        tmp19 = tl.full([1, 1], 1.1920928955078125e-07, tl.float32)
        tmp20 = tl.maximum(tmp18, tmp19, tl.PropagateNan.ALL)
        tmp21 = tmp20.to(tl.float32)
        tmp22 = tmp21.to(tl.float32)
        tmp23 = tl.full([1, 1], 1.0, tl.float32)
        tmp24 = (tmp23 / tmp22)
        tmp25 = tmp6 * tmp24
        tmp26 = libdevice.nearbyint(tmp25)
        tmp27 = tl.full([1, 1], -128.0, tl.float32)
        tmp28 = tl.maximum(tmp26, tmp27, tl.PropagateNan.ALL)
        tmp29 = tl.full([1, 1], 127.0, tl.float32)
        tmp30 = tl.minimum(tmp28, tmp29, tl.PropagateNan.ALL)
        tmp31 = tmp30.to(tl.int8)
        tl.store(out_ptr2 + (r0_1 + 4096*x0), tmp31, None)
        tl.store(out_ptr0 + (x0), tmp3, None)
        tl.store(out_ptr1 + (x0), tmp5, None)
