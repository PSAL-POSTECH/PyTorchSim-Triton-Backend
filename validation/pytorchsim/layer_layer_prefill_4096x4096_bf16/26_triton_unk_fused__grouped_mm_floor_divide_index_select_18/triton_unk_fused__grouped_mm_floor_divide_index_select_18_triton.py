
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'XBLOCK': 2048, 'YBLOCK': 512},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*bf16', 'out_ptr0': '*bf16', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "int64", "shape": [32768], "memory": "dram", "sizes": [32768], "strides": [1]}, {"role": "in", "dtype": "bfloat16", "shape": [8388608], "memory": "dram", "sizes": [4096, 2048], "strides": [2048, 1]}, {"role": "out", "dtype": "bfloat16", "shape": [67108864], "memory": "dram", "sizes": [32768, 2048], "strides": [2048, 1]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"ynumel": 32768, "xnumel": 2048}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__grouped_mm_floor_divide_index_select_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '5DB9D83003877240C79D6D40BC0726A39846C73AADEE7CB46E215B9247442CFB', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__grouped_mm_floor_divide_index_select_18(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 32768
    xnumel = 2048
    for yoffset in range(0, ynumel, YBLOCK):
        yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
        ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
        xoffset = 0
        xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
        xmask = tl.full([XBLOCK], True, tl.int1)[None, :]
        y0 = yindex
        x1 = xindex
        tmp0 = tl.load(in_ptr0 + (y0), None, eviction_policy='evict_last')
        tmp1 = tl.full([1, 1], 8, tl.int64)
        tmp2 = tl.full([1, 1], 0, tl.int32)
        tmp3 = tl.full([1, 1], 1, tl.int32)
        tmp4 = tmp1 == tmp2
        tmp5 = tl.where(tmp4, tmp3, tmp1)
        tmp6 = tmp5 < tmp2
        tmp7 = tmp2 - tmp0
        tmp8 = tl.where(tmp6, tmp7, tmp0)
        tmp9 = tmp2 - tmp5
        tmp10 = tl.where(tmp6, tmp9, tmp5)
        tmp11 = tmp8 < tmp2
        tmp12 = ~tmp8
        tmp13 = tl.where(tmp11, tmp12, tmp8)
        tmp14 = tmp13 // tmp10
        tmp15 = ~tmp14
        tmp16 = tl.where(tmp11, tmp15, tmp14)
        tmp17 = tl.where(tmp4, tmp2, tmp16)
        tmp18 = (tl.full([1, 1], 4096, tl.int32)).to(tl.int32)
        tmp19 = tmp17 + tmp18
        tmp20 = tmp17 < 0
        tmp21 = tl.where(tmp20, tmp19, tmp17)
        tl.device_assert((0 <= tmp21) & (tmp21 < 4096), "index out of bounds: 0 <= tmp21 < 4096")
        tmp23 = tl.load(in_ptr1 + (x1 + 2048*tmp21), None).to(tl.float32)
        tl.store(out_ptr0 + (x1 + 2048*y0), tmp23, None)
