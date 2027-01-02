
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.fixed_config(
    config={'WBLOCK': 1024, 'ZBLOCK': 8, 'YBLOCK': 64, 'XBLOCK': 2},
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*bf16', 'out_ptr0': '*bf16', 'wnumel': 'i32', 'znumel': 'i32', 'ynumel': 'i32', 'xnumel': 'i32', 'WBLOCK': 'constexpr', 'ZBLOCK': 'constexpr', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='npu', index=0, multi_processor_count=1, cc=0, major=None, regs_per_multiprocessor=None, max_threads_per_multi_processor=None, max_threads_per_block=1024, warp_size=None), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': False, 'launch_pdl': False, 'disable_ftz': False, 'backend_options': {'pytorchsim_spec': '{"args": [{"role": "in", "dtype": "bfloat16", "shape": [655360], "memory": "scratchpad", "sizes": [5, 2, 64, 1024], "strides": [128, 1, 2, 640], "assigned": true, "readers": [{"loops": [[1024, 640], [5, 128], [64, 2], [2, 1]], "reduced": []}, {"loops": [], "reduced": [], "lanes": 1}]}, {"role": "out", "dtype": "bfloat16", "shape": [655360], "memory": "scratchpad", "sizes": [5, 64, 2, 1024], "strides": [128, 2, 1, 640], "assigned": true, "readers": [{"loops": [[1024, 640], [640, 1]], "reduced": []}, {"loops": [], "reduced": [], "lanes": 1}]}], "grid": [1, 1, 1], "grid_rule": false, "parallel_axes": ["x"], "extra": {"scalar_values": {"wnumel": 1024, "znumel": 5, "ynumel": 64, "xnumel": 2}}}', 'pytorchsim_tog': False, 'pytorchsim_target': '/tmp/ptb/third_party/TOGSim/configs/tpuv6e.yml', 'pytorchsim_lowering': ''}, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'FixedGrid', 'kernel_name': 'triton_unk_fused_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'fixed_grid': [1, 1, 1], 'backend_hash': '183D1C3B2EC6C3B2FD121D97320D030AE2187FC807AD0F71B3607C29C9229779', 'assert_indirect_indexing': False, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_unk_fused_17(in_ptr0, out_ptr0, wnumel, znumel, ynumel, xnumel, WBLOCK : tl.constexpr, ZBLOCK : tl.constexpr, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    wnumel = 1024
    znumel = 5
    ynumel = 64
    xnumel = 2
    woffset = 0
    windex = woffset + tl.arange(0, WBLOCK)[:, None, None, None]
    wmask = tl.full([WBLOCK], True, tl.int1)[:, None, None, None]
    zoffset = 0
    zindex = zoffset + tl.arange(0, ZBLOCK)[None, :, None, None]
    zmask = zindex < znumel
    yoffset = 0
    yindex = yoffset + tl.arange(0, YBLOCK)[None, None, :, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[None, None, :, None]
    xoffset = 0
    xindex = xoffset + tl.arange(0, XBLOCK)[None, None, None, :]
    xmask = tl.full([XBLOCK], True, tl.int1)[None, None, None, :]
    w0 = windex
    x3 = xindex
    y2 = yindex
    z1 = zindex
    tmp0 = tl.load(in_ptr0 + (x3 + 2*y2 + 128*z1 + 640*w0), zmask).to(tl.float32)
    tl.store(out_ptr0 + (x3 + 2*y2 + 128*z1 + 640*w0), tmp0, zmask)
