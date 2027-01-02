
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'XBLOCK': 1024},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': False, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "float32", "shape": [1024], "memory": "scratchpad", "sizes": [1024, 1], "strides": [1, 1024], "assigned": false, "readers": [{"loops": [[1024, 1]], "reduced": []}]}, {"role": "out", "dtype": "bfloat16", "shape": [1024], "memory": "scratchpad", "sizes": [1024, 1], "strides": [1, 1024], "assigned": false, "readers": [{"loops": [[1024, 1]], "reduced": []}, {"loops": [[1024, 1]], "reduced": []}, {"loops": [[1024, 1]], "reduced": []}]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"xnumel": 1024}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/tmp/ptb/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__to_copy_add_mean_pow_rsqrt_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '183D1C3B2EC6C3B2FD121D97320D030AE2187FC807AD0F71B3607C29C9229779', 'assert_indirect_indexing': False, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__to_copy_add_mean_pow_rsqrt_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = 0
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tmp1 = tl.full([1], 5120.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp3 = tmp2.to(tl.bfloat16)
    tmp4 = tmp3.to(tl.float32)
    tmp5 = tmp4.to(tl.bfloat16)
    tmp6 = tmp5.to(tl.float32)
    tmp7 = tmp6.to(tl.bfloat16)
    tmp8 = tmp7.to(tl.float32)
    tmp9 = tl.full([1], 1e-05, tl.float32)
    tmp10 = tmp9.to(tl.bfloat16)
    tmp11 = tmp10.to(tl.float32)
    tmp12 = tmp8 + tmp11
    tmp13 = tmp12.to(tl.bfloat16)
    tmp14 = tmp13.to(tl.float32)
    tmp15 = tmp14.to(tl.bfloat16)
    tmp16 = tmp15.to(tl.float32)
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp17.to(tl.bfloat16)
    tmp19 = tmp18.to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp19, None)
