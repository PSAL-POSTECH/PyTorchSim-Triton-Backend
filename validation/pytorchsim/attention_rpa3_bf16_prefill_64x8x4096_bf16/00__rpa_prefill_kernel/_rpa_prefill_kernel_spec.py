"""vLLM TPU's ragged paged attention v3 on a prompt of 4096 tokens from an empty bf16 KV cache at Llama-3.1-70B's heads,
the kernel PyTorchSim's torchsim::rpa_prefill launches, with the block sizes v3 takes there pinned as constexprs."""
import importlib.util
import os

from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg

HERE = os.path.dirname(os.path.abspath(__file__))


def kernel():
    """The kernel of the module beside this file: a real file, as triton's @jit reads its source."""
    spec = importlib.util.spec_from_file_location('_rpa_prefill_kernel_triton',
                                                  os.path.join(HERE, '_rpa_prefill_kernel_triton.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._rpa_prefill_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = torch.load(os.path.join(HERE, '_rpa_prefill_kernel_inputs.pt'), weights_only=True)
    out['q_ptr'] = torch.randn(33554432, generator=g).to(torch.bfloat16)
    out['kv_ptr'] = torch.randn(8388608, generator=g).to(torch.bfloat16)
    out['c_ptr'] = torch.randn(8388608, generator=g).to(torch.bfloat16)
    out['o_ptr'] = torch.randn(33554432, generator=g).to(torch.bfloat16)
    return out


def reference(inputs):
    """None: tests/cases/workloads/rpa_prefill_bf16.py checks the kernel's values."""
    return {}


CONSTEXPRS = {'HKV': 8, 'T': 4096, 'G': 8, 'D': 128, 'L': 4096, 'PS': 16, 'PPS': 256, 'BQ': 128, 'BQC': 64, 'BKVC': 512, 'LANES': 128, 'SCALE': 0.08838834764831845}
SPEC = KernelSpec(
    name='_rpa_prefill_kernel',
    kernel=kernel,
    signature=dict({'q_ptr': '*bf16', 'kv_ptr': '*bf16', 'c_ptr': '*bf16', 'lens_ptr': '*i32', 'pages_ptr': '*i32',
                    'o_ptr': '*bf16'}, **{n: 'constexpr' for n in CONSTEXPRS}),
    constexprs=CONSTEXPRS,
    args=[
        Arg('q_ptr', 'in', 'bfloat16', (33554432,)),
        Arg('kv_ptr', 'in', 'bfloat16', (8388608,)),
        Arg('c_ptr', 'inout', 'bfloat16', (8388608,)),
        Arg('lens_ptr', 'in', 'int32', (1,)),
        Arg('pages_ptr', 'in', 'int32', (256,)),
        Arg('o_ptr', 'inout', 'bfloat16', (33554432,)),
    ],
    grid=(1, 1, 1),
    parallel_axes=('z', 'y', 'x'),
    reference=reference,
    make_inputs=make_inputs,
)
