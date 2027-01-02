
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'ZBLOCK': 512, 'YBLOCK': 8, 'XBLOCK': 128},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'in_ptr1': '*bf16', 'out_ptr0': '*bf16', 'znumel': 'i32', 'ynumel': 'i32', 'xnumel': 'i32', 'ZBLOCK': 'constexpr', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': False, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [655360], "memory": "scratchpad", "sizes": [640, 1024], "strides": [1, 640], "assigned": true, "readers": [{"loops": [[1024, 640], [5, 128], [128, 1]], "reduced": []}, {"loops": [], "reduced": [], "lanes": 1}]}, {"role": "in", "dtype": "bfloat16", "shape": [1024], "memory": "scratchpad", "sizes": [1024], "strides": [1], "assigned": false, "readers": [{"loops": [[1024, 1]], "reduced": []}]}, {"role": "out", "dtype": "bfloat16", "shape": [655360], "memory": "dram", "sizes": [1, 1024, 5, 128], "strides": [640, 640, 128, 1], "readers": [{"loops": [], "reduced": [], "lanes": 1}]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"znumel": 1024, "ynumel": 5, "xnumel": 128}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/tmp/ptb/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__to_copy_add_cat_div_floor_log_mul_permute_rpa_prefill_unsqueeze_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '183D1C3B2EC6C3B2FD121D97320D030AE2187FC807AD0F71B3607C29C9229779', 'assert_indirect_indexing': False, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__to_copy_add_cat_div_floor_log_mul_permute_rpa_prefill_unsqueeze_view_7(in_ptr0, in_ptr1, out_ptr0, znumel, ynumel, xnumel, ZBLOCK : tl.constexpr, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    znumel = 1024
    ynumel = 5
    xnumel = 128
    for zoffset in range(0, znumel, ZBLOCK):
        zindex = zoffset + tl.arange(0, ZBLOCK)[:, None, None]
        zmask = tl.full([ZBLOCK], True, tl.int1)[:, None, None]
        yoffset = 0
        yindex = yoffset + tl.arange(0, YBLOCK)[None, :, None]
        ymask = yindex < ynumel
        xoffset = 0
        xindex = xoffset + tl.arange(0, XBLOCK)[None, None, :]
        xmask = tl.full([XBLOCK], True, tl.int1)[None, None, :]
        x2 = xindex
        y1 = yindex
        z0 = zindex
        tmp0 = tl.load(in_ptr0 + (x2 + 128*y1 + 640*z0), ymask).to(tl.float32)
        tmp3 = tl.load(in_ptr1 + (z0), None, eviction_policy='evict_last').to(tl.float32)
        tmp1 = tmp0.to(tl.bfloat16)
        tmp2 = tmp1.to(tl.float32)
        tmp4 = tmp3.to(tl.bfloat16)
        tmp5 = tmp4.to(tl.float32)
        tmp6 = tmp2 * tmp5
        tmp7 = tmp6.to(tl.bfloat16)
        tmp8 = tmp7.to(tl.float32)
        tl.store(out_ptr0 + (x2 + 128*y1 + 640*z0), tmp8, ymask)
