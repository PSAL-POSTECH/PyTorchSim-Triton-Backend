"""tpu-inference's MLA v2 attention with its cache write (kernels/mla/v2), a prefill step of its last 128 tokens
of one sequence at a context of 2048 tokens, in Kimi-K2's shape: 64 heads
over a compressed KV of 512 + 64, the 64 padded to 128 as the E4M3 cache of 1024-token pages holds them."""
import importlib.util
import os

from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg

TRITON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_mla_v2_kernel_triton.py')


def kernel():
    from torch._inductor.runtime.triton_helpers import skip_gpu_driver_setup
    spec = importlib.util.spec_from_file_location('_mla_v2_kernel_triton', TRITON_PATH)
    mod = importlib.util.module_from_spec(spec)
    with skip_gpu_driver_setup():
        spec.loader.exec_module(mod)
    return mod._mla_v2_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = {}
    out['q_ptr'] = torch.randn(4194304, generator=g).to(torch.float8_e4m3fn)
    out['qr_ptr'] = torch.randn(1048576, generator=g).to(torch.float8_e4m3fn)
    out['kc_ptr'] = torch.randn(65536, generator=g).to(torch.float8_e4m3fn)
    out['kr_ptr'] = torch.randn(16384, generator=g).to(torch.float8_e4m3fn)
    out['c_ptr'] = torch.randn(5898240, generator=g).to(torch.float8_e4m3fn)
    out['cu_ptr'] = torch.tensor([0, 128], dtype=torch.int32)
    out['lens_ptr'] = torch.tensor([2048], dtype=torch.int32)
    out['pages_ptr'] = torch.zeros(576, dtype=torch.int32)
    out['pages_ptr'][:9] = torch.randperm(9, generator=g).to(torch.int32)
    return out


def reference(inputs):
    """None: this suite times the kernel and does not check its values."""
    return {}


SPEC = KernelSpec(
    name='_mla_v2_kernel',
    kernel=kernel,
    signature={'q_ptr': '*fp8e4nv', 'qr_ptr': '*fp8e4nv', 'kc_ptr': '*fp8e4nv', 'kr_ptr': '*fp8e4nv', 'c_ptr': '*fp8e4nv', 'cu_ptr': '*i32', 'lens_ptr': '*i32', 'pages_ptr': '*i32', 'o_ptr': '*fp8e4nv', 'H': 'constexpr', 'D': 'constexpr', 'R': 'constexpr', 'PS': 'constexpr', 'PPS': 'constexpr', 'BP': 'constexpr', 'BT': 'constexpr', 'NS': 'constexpr', 'SM': 'constexpr', 'BS': 'constexpr', 'QL': 'constexpr'},
    constexprs={'H': 64, 'D': 512, 'R': 128, 'PS': 1024, 'PPS': 9, 'BP': 1, 'BT': 4, 'NS': 16, 'SM': 0.07216878364870323, 'BS': 1, 'QL': 0},
    args=[
        Arg('q_ptr', 'in', 'float8_e4m3fn', (4194304,)),
        Arg('qr_ptr', 'in', 'float8_e4m3fn', (1048576,)),
        Arg('kc_ptr', 'in', 'float8_e4m3fn', (65536,)),
        Arg('kr_ptr', 'in', 'float8_e4m3fn', (16384,)),
        Arg('c_ptr', 'inout', 'float8_e4m3fn', (5898240,)),
        Arg('cu_ptr', 'in', 'int32', (2,)),
        Arg('lens_ptr', 'in', 'int32', (1,)),
        Arg('pages_ptr', 'in', 'int32', (576,)),
        Arg('o_ptr', 'out', 'float8_e4m3fn', (4194304,)),
    ],
    grid=(1, 1, 1),
    parallel_axes=('z', 'y', 'x'),
    reference=reference,
    make_inputs=make_inputs,
    extra={"scalar_args": [],
           "scalar_values": {}},
)
