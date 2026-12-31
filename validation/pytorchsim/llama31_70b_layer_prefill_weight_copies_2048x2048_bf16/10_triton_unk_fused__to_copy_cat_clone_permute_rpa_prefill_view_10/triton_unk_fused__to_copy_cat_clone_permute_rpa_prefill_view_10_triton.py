
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'XBLOCK': 128, 'YBLOCK': 1, 'ZBLOCK': 8},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*bf16', 'znumel': 'i32', 'ynumel': 'i32', 'xnumel': 'i32', 'ZBLOCK': 'constexpr', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': False, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "float32", "shape": [16777216], "memory": "scratchpad", "sizes": [2048, 64, 128], "strides": [8192, 128, 1]}, {"role": "out", "dtype": "bfloat16", "shape": [16777216], "memory": "dram", "sizes": [8, 2048, 8, 128], "strides": [2097152, 1024, 128, 1]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"znumel": 8, "ynumel": 2048, "xnumel": 1024}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/workspace/pytorchsim-triton-compiler/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused__to_copy_cat_clone_permute_rpa_prefill_view_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '951CD824C001D993F5C1AF3963CA7C2C96913AECBA4F5C948C118D52751C93F4', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused__to_copy_cat_clone_permute_rpa_prefill_view_10(in_ptr0, out_ptr0, znumel, ynumel, xnumel, ZBLOCK : tl.constexpr, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    znumel = 8
    ynumel = 2048
    xnumel = 1024
    zoffset = 0
    zindex = zoffset + tl.arange(0, ZBLOCK)[:, None, None]
    zmask = tl.full([ZBLOCK], True, tl.int1)[:, None, None]
    for yoffset in range(0, ynumel, YBLOCK):
        yindex = yoffset + tl.arange(0, YBLOCK)[None, :, None]
        ymask = tl.full([YBLOCK], True, tl.int1)[None, :, None]
        for xoffset in range(0, xnumel, XBLOCK):
            xindex = xoffset + tl.arange(0, XBLOCK)[None, None, :]
            xmask = tl.full([XBLOCK], True, tl.int1)[None, None, :]
            x2 = xindex
            y1 = yindex
            z0 = zindex
            tmp0 = tl.load(in_ptr0 + (x2 + 1024*z0 + 8192*y1), None)
            tmp1 = tmp0.to(tl.bfloat16)
            tmp2 = tmp1.to(tl.float32)
            tmp3 = tmp2.to(tl.bfloat16)
            tmp4 = tmp3.to(tl.float32)
            tl.store(out_ptr0 + (x2 + 1024*y1 + 2097152*z0), tmp4, None)
