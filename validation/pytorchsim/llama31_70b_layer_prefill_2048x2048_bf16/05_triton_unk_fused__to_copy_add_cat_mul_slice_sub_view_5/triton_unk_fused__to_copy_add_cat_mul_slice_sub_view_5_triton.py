
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'XBLOCK': 128, 'YBLOCK': 64, 'ZBLOCK': 128},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'znumel': 'i32', 'ynumel': 'i32', 'xnumel': 'i32', 'ZBLOCK': 'constexpr', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': False, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [16777216], "memory": "dram", "sizes": [2048, 8192], "strides": [8192, 1]}, {"role": "in", "dtype": "float32", "shape": [131072], "memory": "scratchpad", "sizes": [2048, 1, 64], "strides": [64, 131072, 1]}, {"role": "in", "dtype": "float32", "shape": [131072], "memory": "scratchpad", "sizes": [2048, 1, 64], "strides": [64, 131072, 1]}, {"role": "out", "dtype": "float32", "shape": [16777216], "memory": "scratchpad", "sizes": [2048, 64, 128], "strides": [8192, 128, 1]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"znumel": 2048, "ynumel": 64, "xnumel": 128}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__to_copy_add_cat_mul_slice_sub_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '951CD824C001D993F5C1AF3963CA7C2C96913AECBA4F5C948C118D52751C93F4', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__to_copy_add_cat_mul_slice_sub_view_5(in_ptr0, in_ptr1, in_ptr2, out_ptr0, znumel, ynumel, xnumel, ZBLOCK : tl.constexpr, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    znumel = 2048
    ynumel = 64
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
        tmp0 = (x2).to(tl.int32)
        tmp1 = tl.full([1, 1, 1], 0, tl.int64)
        tmp2 = tmp0 >= tmp1
        tmp3 = (x2).to(tl.int64)
        tmp4 = (tmp3).to(tl.int64)
        tmp5 = tl.full([1, 1, 1], 64, tl.int64)
        tmp6 = tmp4 < tmp5
        tmp7 = tl.load(in_ptr0 + (128*y1 + 8192*z0 + (x2)), tmp6, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp8 = tmp7.to(tl.bfloat16)
        tmp9 = tmp8.to(tl.float32)
        tmp10 = tmp9.to(tl.float32)
        tmp11 = tl.load(in_ptr1 + (tl.broadcast_to(64*z0 + (x2), [ZBLOCK, YBLOCK, XBLOCK])), tmp6, eviction_policy='evict_last', other=0.0)
        tmp12 = tmp10 * tmp11
        tmp13 = tl.load(in_ptr0 + (64 + 128*y1 + 8192*z0 + (x2)), tmp6, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp14 = tmp13.to(tl.bfloat16)
        tmp15 = tmp14.to(tl.float32)
        tmp16 = tmp15.to(tl.float32)
        tmp17 = tl.load(in_ptr2 + (tl.broadcast_to(64*z0 + (x2), [ZBLOCK, YBLOCK, XBLOCK])), tmp6, eviction_policy='evict_last', other=0.0)
        tmp18 = tmp16 * tmp17
        tmp19 = tmp12 - tmp18
        tmp20 = tl.full(tmp19.shape, 0.0, tmp19.dtype)
        tmp21 = tl.where(tmp6, tmp19, tmp20)
        tmp22 = tmp0 >= tmp5
        tmp23 = tl.full([1, 1, 1], 128, tl.int64)
        tmp24 = tmp0 < tmp23
        tmp25 = tl.load(in_ptr0 + (64 + 128*y1 + 8192*z0 + ((-64) + x2)), tmp22, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp26 = tmp25.to(tl.bfloat16)
        tmp27 = tmp26.to(tl.float32)
        tmp28 = tmp27.to(tl.float32)
        tmp29 = tl.load(in_ptr1 + (tl.broadcast_to(64*z0 + ((-64) + x2), [ZBLOCK, YBLOCK, XBLOCK])), tmp22, eviction_policy='evict_last', other=0.0)
        tmp30 = tmp28 * tmp29
        tmp31 = tl.load(in_ptr0 + (128*y1 + 8192*z0 + ((-64) + x2)), tmp22, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp32 = tmp31.to(tl.bfloat16)
        tmp33 = tmp32.to(tl.float32)
        tmp34 = tmp33.to(tl.float32)
        tmp35 = tl.load(in_ptr2 + (tl.broadcast_to(64*z0 + ((-64) + x2), [ZBLOCK, YBLOCK, XBLOCK])), tmp22, eviction_policy='evict_last', other=0.0)
        tmp36 = tmp34 * tmp35
        tmp37 = tmp30 + tmp36
        tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
        tmp39 = tl.where(tmp22, tmp37, tmp38)
        tmp40 = tl.where(tmp6, tmp21, tmp39)
        tl.store(out_ptr0 + (x2 + 128*y1 + 8192*z0), tmp40, None)
