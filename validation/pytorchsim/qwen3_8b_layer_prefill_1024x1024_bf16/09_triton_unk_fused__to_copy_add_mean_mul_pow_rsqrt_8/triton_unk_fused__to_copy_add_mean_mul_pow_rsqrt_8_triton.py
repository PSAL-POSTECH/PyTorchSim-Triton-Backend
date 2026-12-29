
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'XBLOCK': 256},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'out_ptr1': '*bf16', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [4194304], "memory": "scratchpad", "sizes": [1024, 4096], "strides": [4096, 1]}, {"role": "in", "dtype": "bfloat16", "shape": [4096], "memory": "dram", "sizes": [4096], "strides": [1]}, {"role": "out", "dtype": "bfloat16", "shape": [4194304], "memory": "scratchpad", "sizes": [1024, 4096], "strides": [4096, 1]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"xnumel": 1024, "r0_numel": 4096}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__to_copy_add_mean_mul_pow_rsqrt_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '27097FCD86E4C8E2CF73E52FC7C18D75AD035859D389322D34D0E39D1B402EB2', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__to_copy_add_mean_mul_pow_rsqrt_8(in_ptr0, in_ptr1, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
    r0_numel = 4096
    R0_BLOCK: tl.constexpr = 4096
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    for xoffset in range(0, xnumel, XBLOCK):
        xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
        xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
        r0_index = tl.arange(0, R0_BLOCK)[None, :]
        r0_offset = 0
        r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        x0 = xindex
        tmp0 = tl.load(in_ptr0 + (r0_1 + 4096*x0), None, eviction_policy='evict_first').to(tl.float32)
        tmp12 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last').to(tl.float32)
        tmp1 = tmp0.to(tl.float32)
        tmp2 = tmp1 * tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
        tmp6 = tl.full([1, 1], 4096.0, tl.float32)
        tmp7 = (tmp5 / tmp6)
        tmp8 = tl.full([1, 1], 1e-06, tl.float32)
        tmp9 = tmp7 + tmp8
        tmp10 = libdevice.rsqrt(tmp9)
        tmp11 = tmp1 * tmp10
        tmp13 = tmp12.to(tl.float32)
        tmp14 = tmp11 * tmp13
        tmp15 = tmp14.to(tl.float32)
        tl.store(out_ptr1 + (r0_1 + 4096*x0), tmp15, None)
