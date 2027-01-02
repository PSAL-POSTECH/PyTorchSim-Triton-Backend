"""An indexed store of a tile the mask leaves almost half of: the scatter ends with the elements that name a place, and
the places past them that the index tile's padding could name keep what they held.
torch equivalent: o[idx[k]] = x[k] for k in range(n), in order."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N, M, B = 2309, 3000, 4096


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ptr_scatter_ends_with_its_mask_kernel(x_ptr, i_ptr, o_ptr, n, B: tl.constexpr):
        k = tl.arange(0, B)
        idx = tl.load(i_ptr + k, mask=k < n, other=0)
        x = tl.load(x_ptr + k, mask=k < n, other=0.0)
        tl.store(o_ptr + idx, x, mask=k < n)

    return ptr_scatter_ends_with_its_mask_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(N, generator=g, dtype=torch.float32), "i": torch.randperm(M, generator=g)[:N].int()}


def reference(inputs):
    import torch
    o = torch.zeros(M, dtype=torch.float32)
    o[inputs["i"].long()] = inputs["x"]
    return {"o": o}


SPEC = KernelSpec(
    name="ptr_scatter_ends_with_its_mask_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "i_ptr": "*i32", "o_ptr": "*fp32", "n": "i32", "B": "constexpr"},
    constexprs={"B": B},
    args=[Arg("x", IN, "float32", (N,)), Arg("i", IN, "int32", (N,)), Arg("o", OUT, "float32", (M,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, extra={"scalar_values": {"n": N}},
)
