"""x * y + z where z is the f32 product negated, in a kernel that refuses fusion (fp_fusion off): the product is
rounded before the add, so every element is exactly 0 on every machine. A fused multiply-add adds the unrounded
product and leaves its rounding error, non-zero for most of these inputs. Breaks if fp_fusion is not read."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N = 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_fma_off_rounds_the_product_kernel(x_ptr, y_ptr, z_ptr, o_ptr, N: tl.constexpr):
        i = tl.arange(0, N)
        tl.store(o_ptr + i, tl.load(x_ptr + i) * tl.load(y_ptr + i) + tl.load(z_ptr + i))

    return ops_fma_off_rounds_the_product_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    x, y = (torch.randn(N, generator=g, dtype=torch.float32) for _ in range(2))
    return {"x": x, "y": y, "z": -(x * y)}


def reference(inputs):
    import torch
    return {"o": torch.zeros(N, dtype=torch.float32)}


SPEC = KernelSpec(
    name="ops_fma_off_rounds_the_product_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "z_ptr": "*fp32", "o_ptr": "*fp32", "N": "constexpr"},
    constexprs={"N": N},
    args=[Arg("x", IN, "float32", (N,)), Arg("y", IN, "float32", (N,)), Arg("z", IN, "float32", (N,)),
          Arg("o", OUT, "float32", (N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0, fp_fusion=False,
)
