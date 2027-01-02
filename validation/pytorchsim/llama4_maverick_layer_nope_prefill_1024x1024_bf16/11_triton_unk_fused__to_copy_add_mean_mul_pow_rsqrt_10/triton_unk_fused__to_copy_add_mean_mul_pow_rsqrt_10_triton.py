
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'YBLOCK': 1024, 'XBLOCK': 1024},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'in_ptr2': '*bf16', 'out_ptr0': '*bf16', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': False, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [5242880], "memory": "scratchpad", "sizes": [1024, 5120], "strides": [5120, 1], "assigned": true, "readers": [{"loops": [[1024, 5120]], "reduced": [[5120, 1]]}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "scratchpad", "sizes": [1024, 1], "strides": [1, 1024], "assigned": false, "readers": [{"loops": [[1024, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [5120], "memory": "scratchpad", "sizes": [5120], "strides": [1], "assigned": false, "readers": [{"loops": [[5120, 1]], "reduced": []}]}, {"role": "out", "dtype": "bfloat16", "shape": [5242880], "memory": "scratchpad", "sizes": [1024, 5120], "strides": [5120, 1], "assigned": true, "readers": [{"loops": [[1024, 5120], [5120, 1]], "reduced": []}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}, {"loops": [[1024, 5120], [5120, 1]], "reduced": []}]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"ynumel": 1024, "xnumel": 5120}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/tmp/ptb/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__to_copy_add_mean_mul_pow_rsqrt_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '183D1C3B2EC6C3B2FD121D97320D030AE2187FC807AD0F71B3607C29C9229779', 'assert_indirect_indexing': False, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__to_copy_add_mean_mul_pow_rsqrt_10(in_ptr0, in_ptr1, in_ptr2, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 5120
    yoffset = 0
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    for xoffset in range(0, xnumel, XBLOCK):
        xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
        xmask = tl.full([XBLOCK], True, tl.int1)[None, :]
        x1 = xindex
        y0 = yindex
        tmp0 = tl.load(in_ptr0 + (x1 + 5120*y0), None).to(tl.float32)
        tmp3 = tl.load(in_ptr1 + (y0), None, eviction_policy='evict_last').to(tl.float32)
        tmp11 = tl.load(in_ptr2 + (x1), None, eviction_policy='evict_last').to(tl.float32)
        tmp1 = tmp0.to(tl.bfloat16)
        tmp2 = tmp1.to(tl.float32)
        tmp4 = tmp3.to(tl.bfloat16)
        tmp5 = tmp4.to(tl.float32)
        tmp6 = tmp2 * tmp5
        tmp7 = tmp6.to(tl.bfloat16)
        tmp8 = tmp7.to(tl.float32)
        tmp9 = tmp8.to(tl.bfloat16)
        tmp10 = tmp9.to(tl.float32)
        tmp12 = tmp11.to(tl.bfloat16)
        tmp13 = tmp12.to(tl.float32)
        tmp14 = tmp10 * tmp13
        tmp15 = tmp14.to(tl.bfloat16)
        tmp16 = tmp15.to(tl.float32)
        tl.store(out_ptr0 + (x1 + 5120*y0), tmp16, None)
