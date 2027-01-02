
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'YBLOCK': 1024, 'XBLOCK': 64},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*bf16', 'in_ptr3': '*bf16', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*bf16', 'out_ptr3': '*bf16', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': False, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "float32", "shape": [1024], "memory": "scratchpad", "sizes": [1024], "strides": [1], "assigned": false, "readers": [{"loops": [[1024, 1]], "reduced": []}, {"loops": [[1024, 1]], "reduced": []}]}, {"role": "in", "dtype": "float32", "shape": [64], "memory": "scratchpad", "sizes": [64], "strides": [1], "assigned": false, "readers": [{"loops": [[64, 1]], "reduced": []}, {"loops": [[64, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [65536], "memory": "scratchpad", "sizes": [64, 1024], "strides": [1, 64], "assigned": true, "readers": [{"loops": [[1024, 64], [64, 1]], "reduced": []}, {"loops": [[1024, 64], [64, 1]], "reduced": []}]}, {"role": "in", "dtype": "bfloat16", "shape": [65536], "memory": "scratchpad", "sizes": [64, 1024], "strides": [1, 64], "assigned": true, "readers": [{"loops": [[1024, 64], [64, 1]], "reduced": []}, {"loops": [[1024, 64], [64, 1]], "reduced": []}]}, {"role": "out", "dtype": "float32", "shape": [65536], "memory": "scratchpad", "sizes": [64, 1024], "strides": [1, 64], "assigned": true, "readers": [{"loops": [[1024, 64], [64, 1]], "reduced": []}, {"loops": [[1024, 64], [64, 1]], "reduced": []}, {"loops": [[1024, 64], [64, 1]], "reduced": []}, {"loops": [[1024, 64], [64, 1]], "reduced": []}]}, {"role": "out", "dtype": "float32", "shape": [65536], "memory": "scratchpad", "sizes": [64, 1024], "strides": [1, 64], "assigned": true, "readers": [{"loops": [[1024, 64], [64, 1]], "reduced": []}, {"loops": [[1024, 64], [64, 1]], "reduced": []}, {"loops": [[1024, 64], [64, 1]], "reduced": []}, {"loops": [[1024, 64], [64, 1]], "reduced": []}]}, {"role": "out", "dtype": "bfloat16", "shape": [65536], "memory": "scratchpad", "sizes": [64, 1024], "strides": [1, 64], "assigned": true, "readers": [{"loops": [[1024, 64], [64, 1]], "reduced": []}]}, {"role": "out", "dtype": "bfloat16", "shape": [65536], "memory": "scratchpad", "sizes": [64, 1024], "strides": [1, 64], "assigned": true, "readers": [{"loops": [[1024, 64], [64, 1]], "reduced": []}]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"ynumel": 1024, "xnumel": 64}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/tmp/ptb/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__to_copy_add_cos_mul_select_sin_sub_unsqueeze_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 4, 'num_reduction': 0, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '183D1C3B2EC6C3B2FD121D97320D030AE2187FC807AD0F71B3607C29C9229779', 'assert_indirect_indexing': False, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__to_copy_add_cos_mul_select_sin_sub_unsqueeze_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, out_ptr3, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 64
    yoffset = 0
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = 0
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = tl.full([XBLOCK], True, tl.int1)[None, :]
    y0 = yindex
    x1 = xindex
    tmp0 = tl.load(in_ptr0 + (y0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x1 + 64*y0), None).to(tl.float32)
    tmp10 = tl.load(in_ptr3 + (x1 + 64*y0), None).to(tl.float32)
    tmp2 = tmp0 * tmp1
    tmp3 = tl_math.cos(tmp2)
    tmp4 = tl_math.sin(tmp2)
    tmp6 = tmp5.to(tl.bfloat16)
    tmp7 = tmp6.to(tl.float32)
    tmp8 = tmp7.to(tl.float32)
    tmp9 = tmp8 * tmp3
    tmp11 = tmp10.to(tl.bfloat16)
    tmp12 = tmp11.to(tl.float32)
    tmp13 = tmp12.to(tl.float32)
    tmp14 = tmp13 * tmp4
    tmp15 = tmp9 - tmp14
    tmp16 = tmp15.to(tl.bfloat16)
    tmp17 = tmp16.to(tl.float32)
    tmp18 = tmp13 * tmp3
    tmp19 = tmp8 * tmp4
    tmp20 = tmp18 + tmp19
    tmp21 = tmp20.to(tl.bfloat16)
    tmp22 = tmp21.to(tl.float32)
    tl.store(out_ptr0 + (x1 + 64*y0), tmp3, None)
    tl.store(out_ptr1 + (x1 + 64*y0), tmp4, None)
    tl.store(out_ptr2 + (x1 + 64*y0), tmp17, None)
    tl.store(out_ptr3 + (x1 + 64*y0), tmp22, None)
