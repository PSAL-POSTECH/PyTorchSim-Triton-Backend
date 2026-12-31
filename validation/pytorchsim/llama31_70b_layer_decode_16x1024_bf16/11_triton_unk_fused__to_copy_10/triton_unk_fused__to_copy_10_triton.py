
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'XBLOCK': 128, 'YBLOCK': 16},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*fp32', 'out_ptr0': '*bf16', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': False, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [8192], "memory": "dram", "sizes": [1, 64, 128], "strides": [8192, 128, 1]}, {"role": "in", "dtype": "float32", "shape": [131072], "memory": "scratchpad", "sizes": [16, 64, 128], "strides": [8192, 128, 1]}, {"role": "out", "dtype": "bfloat16", "shape": [131072], "memory": "scratchpad", "sizes": [16, 8192], "strides": [8192, 1]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"ynumel": 16, "xnumel": 8192}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__to_copy_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '951CD824C001D993F5C1AF3963CA7C2C96913AECBA4F5C948C118D52751C93F4', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__to_copy_10(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 16
    xnumel = 8192
    yoffset = 0
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    for xoffset in range(0, xnumel, XBLOCK):
        xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
        xmask = tl.full([XBLOCK], True, tl.int1)[None, :]
        y0 = yindex
        x1 = xindex
        tmp5 = tl.load(in_ptr1 + (x1 + 8192*y0), None)
        tmp0 = (y0).to(tl.int64)
        tmp1 = (tmp0).to(tl.int64)
        tmp2 = tl.full([1, 1], 1, tl.int64)
        tmp3 = tmp1 < tmp2
        tmp4 = tl.load(in_ptr0 + (tl.broadcast_to(x1, [YBLOCK, XBLOCK])), tmp3, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp6 = tmp5.to(tl.bfloat16)
        tmp7 = tmp6.to(tl.float32)
        tmp8 = tmp7.to(tl.bfloat16)
        tmp9 = tmp8.to(tl.float32)
        tmp10 = tl.where(tmp3, tmp4, tmp9)
        tl.store(out_ptr0 + (x1 + 8192*y0), tmp10, None)
