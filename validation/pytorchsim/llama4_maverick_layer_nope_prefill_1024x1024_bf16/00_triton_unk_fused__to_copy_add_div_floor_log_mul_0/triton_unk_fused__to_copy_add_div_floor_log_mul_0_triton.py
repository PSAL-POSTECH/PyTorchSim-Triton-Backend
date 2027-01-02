
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'XBLOCK': 1024},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': False, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "int32", "shape": [1024], "memory": "dram", "sizes": [1024], "strides": [1], "readers": [{"loops": [[1024, 1]], "reduced": []}]}, {"role": "out", "dtype": "bfloat16", "shape": [1024], "memory": "scratchpad", "sizes": [1024], "strides": [1], "assigned": false, "readers": [{"loops": [[1024, 1]], "reduced": []}]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"xnumel": 1024}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/tmp/ptb/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__to_copy_add_div_floor_log_mul_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '183D1C3B2EC6C3B2FD121D97320D030AE2187FC807AD0F71B3607C29C9229779', 'assert_indirect_indexing': False, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__to_copy_add_div_floor_log_mul_0(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = 0
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tmp1 = tmp0.to(tl.bfloat16)
    tmp2 = tmp1.to(tl.float32)
    tmp3 = tmp2.to(tl.bfloat16)
    tmp4 = tmp3.to(tl.float32)
    tmp5 = tmp4.to(tl.bfloat16)
    tmp6 = tmp5.to(tl.float32)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp7.to(tl.bfloat16)
    tmp9 = tmp8.to(tl.float32)
    tmp10 = tmp6 + tmp9
    tmp11 = tmp10.to(tl.bfloat16)
    tmp12 = tmp11.to(tl.float32)
    tmp13 = tmp12.to(tl.bfloat16)
    tmp14 = tmp13.to(tl.float32)
    tmp15 = tl.full([1], 0.0001220703125, tl.float32)
    tmp16 = tmp15.to(tl.bfloat16)
    tmp17 = tmp16.to(tl.float32)
    tmp18 = tmp14 * tmp17
    tmp19 = tmp18.to(tl.bfloat16)
    tmp20 = tmp19.to(tl.float32)
    tmp21 = tmp20.to(tl.bfloat16)
    tmp22 = tmp21.to(tl.float32)
    tmp23 = libdevice.floor(tmp22)
    tmp24 = tmp23.to(tl.bfloat16)
    tmp25 = tmp24.to(tl.float32)
    tmp26 = tmp25.to(tl.bfloat16)
    tmp27 = tmp26.to(tl.float32)
    tmp28 = tmp27 + tmp9
    tmp29 = tmp28.to(tl.bfloat16)
    tmp30 = tmp29.to(tl.float32)
    tmp31 = tmp30.to(tl.bfloat16)
    tmp32 = tmp31.to(tl.float32)
    tmp33 = tl_math.log(tmp32)
    tmp34 = tmp33.to(tl.bfloat16)
    tmp35 = tmp34.to(tl.float32)
    tmp36 = tmp35.to(tl.bfloat16)
    tmp37 = tmp36.to(tl.float32)
    tmp38 = tl.full([1], 0.1, tl.float32)
    tmp39 = tmp38.to(tl.bfloat16)
    tmp40 = tmp39.to(tl.float32)
    tmp41 = tmp37 * tmp40
    tmp42 = tmp41.to(tl.bfloat16)
    tmp43 = tmp42.to(tl.float32)
    tmp44 = tmp43.to(tl.bfloat16)
    tmp45 = tmp44.to(tl.float32)
    tmp46 = tmp45 + tmp9
    tmp47 = tmp46.to(tl.bfloat16)
    tmp48 = tmp47.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp48, None)
