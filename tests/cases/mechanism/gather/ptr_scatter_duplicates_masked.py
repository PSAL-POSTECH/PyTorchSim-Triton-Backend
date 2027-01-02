"""An indexed store of a masked one-dimensional tile into a tensor of no power of two: the scatter keeps the last of
equal indices, writes nothing for a masked element, and leaves the elements no index names.
torch equivalent: o[idx[k] + 3] = x[k] for k in range(n), in order."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N, M, B = 1500, 3000, 2048


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ptr_scatter_duplicates_masked_kernel(x_ptr, i_ptr, o_ptr, n, B: tl.constexpr):
        k = tl.arange(0, B)
        idx = tl.load(i_ptr + k, mask=k < n, other=0)
        x = tl.load(x_ptr + k, mask=k < n, other=0.0)
        tl.store(o_ptr + 3 + idx, x, mask=k < n)

    return ptr_scatter_duplicates_masked_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(N, generator=g, dtype=torch.float32),
            "i": torch.randint(0, 900, (N,), generator=g, dtype=torch.int32) * 3}


def reference(inputs):
    import torch
    o = torch.zeros(M, dtype=torch.float32)
    for x, i in zip(inputs["x"], inputs["i"].tolist()):
        o[3 + i] = x
    return {"o": o}


SPEC = KernelSpec(
    name="ptr_scatter_duplicates_masked_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "i_ptr": "*i32", "o_ptr": "*fp32", "n": "i32", "B": "constexpr"},
    constexprs={"B": B},
    args=[Arg("x", IN, "float32", (N,)), Arg("i", IN, "int32", (N,)), Arg("o", OUT, "float32", (M,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, extra={"scalar_values": {"n": N}},
)
