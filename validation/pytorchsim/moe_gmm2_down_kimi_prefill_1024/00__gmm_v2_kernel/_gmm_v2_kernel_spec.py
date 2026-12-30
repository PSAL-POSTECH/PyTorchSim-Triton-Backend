"""tokamax's gmm_v2, as vLLM TPU runs the experts' down projection of Kimi-K2-Thinking, over the rows one chip of 8 gets in a
prefill step of 1024 tokens: the experts of ROWS, those many rows each, times fp8 weights. The experts of the chip that get
no row are left out; the kernel reads nothing of them."""
import importlib.util
import os

from pytorchsim_triton_compiler.contract.kernel_spec import Arg, KernelSpec

TRITON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_gmm_v2_kernel_triton.py')
ROWS = (9, 38, 28, 7, 59, 30, 20, 8, 27, 25, 16, 36, 11, 7, 184, 24, 38, 29, 9, 14, 14, 15, 14, 153, 18, 15, 11, 66,
        16, 7, 31, 1, 5, 30, 7, 15, 14, 23, 3, 49, 49, 17, 20, 45, 18, 16, 5, 32)
OFFSET = 3      # the chip's first row, past an 8-row boundary: the rows before it are another chip's
K, N, H, QB, TILE_M = 2048, 7168, 1, 512, 512
E, M = len(ROWS), OFFSET + sum(ROWS)


def steps():
    """(expert, first row) of each step, a step an expert's next rows up to TILE_M from an 8-row boundary, and the end row;
    three empty steps follow, which the kernel reads ahead."""
    groups, starts, at = [], [], OFFSET
    for e, n in enumerate(ROWS):
        end = at + n
        while at < end:
            groups.append(e)
            starts.append(at)
            at = min(at - at % 8 + TILE_M, end)
    return groups + [0] * 3, starts + [at] * 4


GROUPS, STARTS = steps()
BUCKETS = {(end - (at - at % 8) - 1) // 128 for at, end in zip(STARTS, STARTS[1:-3])}
assert BUCKETS in ({0}, {0, 1}), BUCKETS     # those the kernel has a step for


def kernel():
    from torch._inductor.runtime.triton_helpers import skip_gpu_driver_setup
    spec = importlib.util.spec_from_file_location('_gmm_v2_kernel_triton', TRITON_PATH)
    mod = importlib.util.module_from_spec(spec)
    with skip_gpu_driver_setup():
        spec.loader.exec_module(mod)
    return mod._gmm_v2_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {'a_ptr': torch.randn(M, K, generator=g).to(torch.bfloat16),
            'w_ptr': (torch.randn(K, H * N, generator=g) * 64).to(torch.float8_e4m3fn).repeat(E, 1, 1),
            's_ptr': torch.full((E, K // QB, H * N), 2.0 ** -13), 'group_ptr': torch.tensor(GROUPS, dtype=torch.int32),
            'm_ptr': torch.tensor(STARTS, dtype=torch.int32), 'n_ptr': torch.tensor([len(GROUPS) - 3], dtype=torch.int32)}


def reference(inputs):
    """None: this suite times the kernel and does not check its values."""
    return {}


CONSTEXPRS = {'K': K, 'N': N, 'QB': QB, 'TM': 128 * (max(BUCKETS) + 1), 'BUCKETS': sum(1 << b for b in BUCKETS), 'BN': 1024,
              'ACT': 0}
SPEC = KernelSpec(
    name='_gmm_v2_kernel',
    kernel=kernel,
    signature={'a_ptr': '*bf16', 'w_ptr': '*fp8e4nv', 's_ptr': '*fp32', 'group_ptr': '*i32', 'm_ptr': '*i32', 'n_ptr': '*i32',
               'o_ptr': '*bf16', **{n: 'constexpr' for n in CONSTEXPRS}},
    constexprs=CONSTEXPRS,
    args=[
        Arg('a_ptr', 'in', 'bfloat16', (M, K)),
        Arg('w_ptr', 'in', 'float8_e4m3fn', (E, K, H * N)),
        Arg('s_ptr', 'in', 'float32', (E, K // QB, H * N)),
        Arg('group_ptr', 'in', 'int32', (len(GROUPS),)),
        Arg('m_ptr', 'in', 'int32', (len(STARTS),)),
        Arg('n_ptr', 'in', 'int32', (1,)),
        Arg('o_ptr', 'out', 'bfloat16', (M, N)),
    ],
    grid=(1, 1, 1),
    parallel_axes=('z', 'y', 'x'),
    reference=reference,
    make_inputs=make_inputs,
)
