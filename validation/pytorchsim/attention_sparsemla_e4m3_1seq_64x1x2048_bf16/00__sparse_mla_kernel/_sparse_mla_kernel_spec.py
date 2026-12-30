"""tpu-inference's SparseMLA (kernels/experimental/deepseek_v4/core_attention/sparse_mla.py), one call over 4 tokens in
one program, in DeepSeek-V4-Flash's shape: 64 heads of 512 dims over the 512 entries gathered for each token, whose
first 448 dims are E4M3 codes with a scale for every 64 of them. The entries are in DRAM and the rest in the
scratchpad. The TPU has the entries in the scratchpad too; the compiler refuses them there, as the kernel reads their
scales and their last dims from lane 64 on."""
import importlib.util
import os

from pytorchsim_triton_compiler.contract.kernel_spec import DRAM, SCRATCHPAD, Arg, KernelSpec

TRITON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_sparse_mla_kernel_triton.py')
TOKENS = 4


def kernel():
    from torch._inductor.runtime.triton_helpers import skip_gpu_driver_setup
    spec = importlib.util.spec_from_file_location('_sparse_mla_kernel_triton', TRITON_PATH)
    mod = importlib.util.module_from_spec(spec)
    with skip_gpu_driver_setup():
        spec.loader.exec_module(mod)
    return mod._sparse_mla_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randn(TOKENS, 512, 512, generator=g).to(torch.float8_e4m3fn).view(torch.uint8)
    codes[:, :, 448:] = 127     # the scales, all 1
    return {'q_ptr': torch.randn(TOKENS, 64, 512, generator=g).to(torch.bfloat16),
            'acc_ptr': torch.randn(TOKENS, 64, 512, generator=g).to(torch.bfloat16),
            'l_ptr': torch.ones(TOKENS, 128), 'm_ptr': torch.zeros(TOKENS, 128), 'nope_ptr': codes,
            'rope_ptr': torch.randn(TOKENS, 512, 128, generator=g).to(torch.bfloat16), 'sink_ptr': torch.zeros(64),
            'cnt_ptr': torch.full((TOKENS,), 512, dtype=torch.int32), 'seq_ptr': torch.tensor([0, TOKENS], dtype=torch.int32)}


def reference(inputs):
    """None: this suite times the kernel and does not check its values."""
    return {}


SPEC = KernelSpec(
    name='_sparse_mla_kernel',
    kernel=kernel,
    signature={'q_ptr': '*bf16', 'acc_ptr': '*bf16', 'l_ptr': '*fp32', 'm_ptr': '*fp32', 'nope_ptr': '*u8', 'rope_ptr': '*bf16', 'sink_ptr': '*fp32', 'cnt_ptr': '*i32', 'seq_ptr': '*i32', 'o_ptr': '*bf16', 'H': 'constexpr', 'HL': 'constexpr', 'D': 'constexpr', 'DN': 'constexpr', 'NW': 'constexpr', 'RW': 'constexpr', 'K': 'constexpr', 'SM': 'constexpr', 'B': 'constexpr', 'LB': 'constexpr'},
    constexprs={'H': 64, 'HL': 128, 'D': 512, 'DN': 448, 'NW': 512, 'RW': 128, 'K': 512, 'SM': 0.04419417382415922, 'B': 4, 'LB': 2},
    args=[
        Arg('q_ptr', 'in', 'bfloat16', (TOKENS, 64, 512), SCRATCHPAD),
        Arg('acc_ptr', 'in', 'bfloat16', (TOKENS, 64, 512), SCRATCHPAD),
        Arg('l_ptr', 'in', 'float32', (TOKENS, 128), SCRATCHPAD),
        Arg('m_ptr', 'in', 'float32', (TOKENS, 128), SCRATCHPAD),
        Arg('nope_ptr', 'in', 'uint8', (TOKENS, 512, 512), DRAM),
        Arg('rope_ptr', 'in', 'bfloat16', (TOKENS, 512, 128), DRAM),
        Arg('sink_ptr', 'in', 'float32', (64,), SCRATCHPAD),
        Arg('cnt_ptr', 'in', 'int32', (TOKENS,), SCRATCHPAD),
        Arg('seq_ptr', 'in', 'int32', (2,), SCRATCHPAD),
        Arg('o_ptr', 'out', 'bfloat16', (TOKENS, 64, 512), SCRATCHPAD),
    ],
    grid=(1, 1, 1),
    parallel_axes=('z', 'y', 'x'),
    reference=reference,
    make_inputs=make_inputs,
)
