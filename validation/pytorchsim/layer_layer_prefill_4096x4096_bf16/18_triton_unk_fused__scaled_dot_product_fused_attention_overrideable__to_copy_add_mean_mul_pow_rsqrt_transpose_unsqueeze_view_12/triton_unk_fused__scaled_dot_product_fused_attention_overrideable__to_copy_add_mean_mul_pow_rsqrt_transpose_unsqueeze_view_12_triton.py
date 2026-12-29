
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'XBLOCK': 128, 'YBLOCK': 32, 'ZBLOCK': 256},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*fp32', 'in_ptr2': '*bf16', 'in_ptr3': '*fp32', 'in_ptr4': '*bf16', 'in_ptr5': '*fp32', 'out_ptr0': '*bf16', 'znumel': 'i32', 'ynumel': 'i32', 'xnumel': 'i32', 'ZBLOCK': 'constexpr', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [16777216], "memory": "dram", "sizes": [4096, 4096], "strides": [4096, 1]}, {"role": "in", "dtype": "float32", "shape": [131072], "memory": "dram", "sizes": [4096, 32, 1], "strides": [32, 1, 131072]}, {"role": "in", "dtype": "bfloat16", "shape": [128], "memory": "dram", "sizes": [128], "strides": [1]}, {"role": "in", "dtype": "float32", "shape": [524288], "memory": "dram", "sizes": [4096, 128], "strides": [128, 1]}, {"role": "in", "dtype": "bfloat16", "shape": [16777216], "memory": "scratchpad", "sizes": [4096, 32, 128], "strides": [4096, 128, 1]}, {"role": "in", "dtype": "float32", "shape": [524288], "memory": "dram", "sizes": [4096, 128], "strides": [128, 1]}, {"role": "out", "dtype": "bfloat16", "shape": [16777216], "memory": "dram", "sizes": [1, 32, 4096, 128], "strides": [16777216, 128, 4096, 1]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"znumel": 4096, "ynumel": 32, "xnumel": 128}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__scaled_dot_product_fused_attention_overrideable__to_copy_add_mean_mul_pow_rsqrt_transpose_unsqueeze_view_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '27097FCD86E4C8E2CF73E52FC7C18D75AD035859D389322D34D0E39D1B402EB2', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__scaled_dot_product_fused_attention_overrideable__to_copy_add_mean_mul_pow_rsqrt_transpose_unsqueeze_view_12(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, znumel, ynumel, xnumel, ZBLOCK : tl.constexpr, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    znumel = 4096
    ynumel = 32
    xnumel = 128
    for zoffset in range(0, znumel, ZBLOCK):
        zindex = zoffset + tl.arange(0, ZBLOCK)[:, None, None]
        zmask = tl.full([ZBLOCK], True, tl.int1)[:, None, None]
        yoffset = 0
        yindex = yoffset + tl.arange(0, YBLOCK)[None, :, None]
        ymask = tl.full([YBLOCK], True, tl.int1)[None, :, None]
        xoffset = 0
        xindex = xoffset + tl.arange(0, XBLOCK)[None, None, :]
        xmask = tl.full([XBLOCK], True, tl.int1)[None, None, :]
        x2 = xindex
        y1 = yindex
        z0 = zindex
        tmp0 = tl.load(in_ptr0 + (x2 + 128*y1 + 4096*z0), None).to(tl.float32)
        tmp2 = tl.load(in_ptr1 + (y1 + 32*z0), None, eviction_policy='evict_last')
        tmp9 = tl.load(in_ptr2 + (x2), None, eviction_policy='evict_last').to(tl.float32)
        tmp14 = tl.load(in_ptr3 + (x2 + 128*z0), None, eviction_policy='evict_last')
        tmp16 = tl.load(in_ptr4 + (x2 + 128*y1 + 4096*z0), None).to(tl.float32)
        tmp18 = tl.load(in_ptr5 + (x2 + 128*z0), None, eviction_policy='evict_last')
        tmp1 = tmp0.to(tl.float32)
        tmp3 = tl.full([1, 1, 1], 128.0, tl.float32)
        tmp4 = (tmp2 / tmp3)
        tmp5 = tl.full([1, 1, 1], 1e-06, tl.float32)
        tmp6 = tmp4 + tmp5
        tmp7 = libdevice.rsqrt(tmp6)
        tmp8 = tmp1 * tmp7
        tmp10 = tmp9.to(tl.float32)
        tmp11 = tmp8 * tmp10
        tmp12 = tmp11.to(tl.float32)
        tmp13 = tmp12.to(tl.float32)
        tmp15 = tmp13 * tmp14
        tmp17 = tmp16.to(tl.float32)
        tmp19 = tmp17 * tmp18
        tmp20 = tmp15 + tmp19
        tmp21 = tmp20.to(tl.float32)
        tl.store(out_ptr0 + (x2 + 128*y1 + 4096*z0), tmp21, None)
