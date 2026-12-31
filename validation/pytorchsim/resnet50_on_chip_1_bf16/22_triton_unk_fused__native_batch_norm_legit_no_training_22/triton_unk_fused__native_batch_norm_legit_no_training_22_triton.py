
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'XBLOCK': 1024},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': False, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "scratchpad", "sizes": [1024], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "scratchpad", "sizes": [1024], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "scratchpad", "sizes": [1024], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "scratchpad", "sizes": [1024], "strides": [1]}, {"role": "out", "dtype": "float32", "shape": [1024], "memory": "scratchpad", "sizes": [1024], "strides": [1]}, {"role": "out", "dtype": "float32", "shape": [1024], "memory": "scratchpad", "sizes": [1024], "strides": [1]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"xnumel": 1024}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__native_batch_norm_legit_no_training_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': 'F561F6E0FB4FCB89D9E127DBC59C43854E084A12AD1F0E9CE0EE999303D961B6', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__native_batch_norm_legit_no_training_22(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1024
    xoffset = 0
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (x0), None).to(tl.float32)
    tmp8 = tl.load(in_ptr2 + (x0), None).to(tl.float32)
    tmp10 = tl.load(in_ptr3 + (x0), None).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp1 * tmp6
    tmp9 = tmp8.to(tl.float32)
    tmp11 = tmp10.to(tl.float32)
    tmp12 = tmp11 * tmp7
    tmp13 = tmp9 - tmp12
    tl.store(out_ptr0 + (x0), tmp7, None)
    tl.store(out_ptr1 + (x0), tmp13, None)
