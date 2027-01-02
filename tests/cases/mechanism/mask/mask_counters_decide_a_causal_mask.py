"""exp of a 256 x 256 tile under a causal mask, whose rows and columns are counters: where a register of 8 elements lies
on one side of the diagonal in every lane, the compiler knows what the mask holds.

`expect_ir` pins the registers the EUP is pushed: of the 2 x 2 blocks of 128 x 128 the one above the diagonal computes
nothing, so 3 blocks of 16 registers a lane are pushed, not 4. The values pin that the elements hidden are 0."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N = 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_counters_decide_a_causal_mask_kernel(x_ptr, o_ptr, N: tl.constexpr):
        r = tl.arange(0, N)
        at = r[:, None] * N + r[None, :]
        seen = r[:, None] >= r[None, :]
        x = tl.where(seen, tl.load(x_ptr + at), float("-inf"))
        tl.store(o_ptr + at, tl.where(seen, tl.exp(x), 0.0))

    return mask_counters_decide_a_causal_mask_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(N * N, generator=g, dtype=torch.float32)}


def reference(inputs):
    import torch
    return {"o": torch.tril(torch.exp(inputs["x"].reshape(N, N))).reshape(-1)}


SPEC = KernelSpec(
    name="mask_counters_decide_a_causal_mask_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "N": "constexpr"},
    constexprs={"N": N},
    args=[Arg("x", IN, "float32", (N * N,)), Arg("o", OUT, "float32", (N * N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    expect_ir={"4-codegen.mlir": {'"llvm.riscv.sf.vc.vv.se"': 48}},
    expect_ir_on={"tpuv3": {"4-codegen.mlir": {}}},     # no unit is declared for tpuv3: its loops stay loops
)
