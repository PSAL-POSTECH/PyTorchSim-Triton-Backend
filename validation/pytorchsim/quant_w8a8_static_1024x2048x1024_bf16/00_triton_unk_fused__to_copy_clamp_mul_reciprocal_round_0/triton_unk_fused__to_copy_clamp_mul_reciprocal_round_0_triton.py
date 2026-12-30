
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'XBLOCK': 2048},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*fp32', 'out_ptr0': '*i8', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [2097152], "memory": "dram", "sizes": [1024, 2048], "strides": [2048, 1]}, {"role": "in", "dtype": "float32", "shape": [1], "memory": "dram", "sizes": [1, 1], "strides": [1, 1]}, {"role": "out", "dtype": "int8", "shape": [2097152], "memory": "scratchpad", "sizes": [1024, 2048], "strides": [2048, 1]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"xnumel": 2097152}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__to_copy_clamp_mul_reciprocal_round_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '49C524AE5B479FD3682E9CF3E35D4F49351609F2DBD5DD93AAEA23ACCF4B0B07', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__to_copy_clamp_mul_reciprocal_round_0(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2097152
    for xoffset in range(0, xnumel, XBLOCK):
        xindex = xoffset + tl.arange(0, XBLOCK)[:]
        xmask = tl.full([XBLOCK], True, tl.int1)[:]
        x0 = xindex
        tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
        tmp2 = tl.load(in_ptr1 + (0))
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK])
        tmp1 = tmp0.to(tl.float32)
        tmp4 = tl.full([1], 1.0, tl.float32)
        tmp5 = (tmp4 / tmp3)
        tmp6 = tmp1 * tmp5
        tmp7 = libdevice.nearbyint(tmp6)
        tmp8 = tl.full([1], -128.0, tl.float32)
        tmp9 = tl.maximum(tmp7, tmp8, tl.PropagateNan.ALL)
        tmp10 = tl.full([1], 127.0, tl.float32)
        tmp11 = tl.minimum(tmp9, tmp10, tl.PropagateNan.ALL)
        tmp12 = tmp11.to(tl.int8)
        tl.store(out_ptr0 + (x0), tmp12, None)
