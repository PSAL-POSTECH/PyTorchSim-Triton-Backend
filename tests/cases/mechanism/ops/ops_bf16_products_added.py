"""Products of two bf16 values added to f32 ones. A sum that is rounded to bf16 is Zvfbfwma's vfwmaccbf16 on a machine
that names it, two widenings, a product and a sum on another, with the same bits; one stored as f32 is these on both.
Breaks on a functional simulator without the extension, on an operand in the wrong place, and where a start value read
again (x) is written over."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract import machine
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N = 8192            # 64 elements a lane, two register groups of 32 f32
# x + a * b, c + a * a and the two of x * 0.7 + a * c + b * b, on each group
FUSED = 2 * 4 if "zvfbfwma" in machine.subtarget().isa else 0


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_bf16_products_added_kernel(a_ptr, b_ptr, c_ptr, x_ptr, o_ptr, w_ptr, N: tl.constexpr):
        i = tl.arange(0, N)
        a, b, c = [tl.load(p + i).to(tl.float32) for p in (a_ptr, b_ptr, c_ptr)]
        x = tl.load(x_ptr + i)
        both = x * 3.0 + c * c
        tl.store(o_ptr + i, (x + a * b).to(tl.bfloat16))
        tl.store(o_ptr + N + i, (c + a * a).to(tl.bfloat16))
        tl.store(o_ptr + 2 * N + i, (x * 0.7 + a * c + b * b).to(tl.bfloat16))
        tl.store(o_ptr + 3 * N + i, both.to(tl.bfloat16))
        tl.store(w_ptr + i, both)
        tl.store(w_ptr + N + i, x + b * c)

    return ops_bf16_products_added_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    a, b, c = (torch.randn(N, generator=g).to(torch.bfloat16) for _ in range(3))
    x = torch.randn(N, generator=g)
    a[:6] = torch.tensor([0.0, -0.0, float("inf"), 1.0, 9.2e-41, 3.0e38])
    b[:6] = torch.tensor([-1.0, 2.0, 1.0, float("inf"), 1.0, 1.0])
    x[:4] = torch.tensor([0.0, -0.0, float("nan"), float("-inf")])
    return {"a": a, "b": b, "c": c, "x": x}


def reference(inputs):
    import torch
    a, b, c = (inputs[k].float() for k in "abc")
    x = inputs["x"]
    both = x * 3.0 + c * c
    rounded = [x + a * b, c + a * a, x * 0.7 + a * c + b * b, both]
    return {"o": torch.cat(rounded).to(torch.bfloat16), "w": torch.cat([both, x + b * c])}


SPEC = KernelSpec(
    name="ops_bf16_products_added_kernel", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*bf16", "x_ptr": "*fp32", "o_ptr": "*bf16",
               "w_ptr": "*fp32", "N": "constexpr"},
    constexprs={"N": N},
    args=[Arg("a", IN, "bfloat16", (N,)), Arg("b", IN, "bfloat16", (N,)), Arg("c", IN, "bfloat16", (N,)),
          Arg("x", IN, "float32", (N,)), Arg("o", OUT, "bfloat16", (4 * N,)), Arg("w", OUT, "float32", (2 * N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"3-target-specific.mlir": {'"llvm.riscv.vfwmaccbf16"': FUSED}},
)
