"""A softmax over a window's scores, 64 rows, beside a value product 128 columns wide.

WHAT IT PINS. The value product fills more lanes with its columns than with its rows, so it is not
turned (PyTorchSimAnchorLayouts.cpp, turnedDots). It only reads the scores' softmax, so the scores'
dot is turned all the same: the row max and sum stay in their lanes and the probabilities cross
once, as in v6e's window attention.

torch equivalent: softmax(a @ b) @ v
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, K, C = 64, 128, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_dot_turned_beside_a_wide_product_kernel(
            a_ptr, b_ptr, v_ptr, o_ptr, R: tl.constexpr, K: tl.constexpr, C: tl.constexpr):
        r = tl.arange(0, R)
        k = tl.arange(0, K)
        c = tl.arange(0, C)
        a = tl.load(a_ptr + r[:, None] * K + k[None, :])
        b = tl.load(b_ptr + k[:, None] * R + r[None, :])
        v = tl.load(v_ptr + r[:, None] * C + c[None, :])
        s = tl.dot(a, b, out_dtype=tl.float32)
        p = tl.exp(s - tl.max(s, axis=1)[:, None])
        l = tl.sum(p, axis=1)
        acc = tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
        tl.store(o_ptr + r[:, None] * C + c[None, :], acc / l[:, None])

    return ops_dot_turned_beside_a_wide_product_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(R * K, generator=g).to(torch.bfloat16),
            "b": torch.randn(K * R, generator=g).to(torch.bfloat16),
            "v": torch.randn(R * C, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    s = inputs["a"].float().reshape(R, K) @ inputs["b"].float().reshape(K, R)
    return {"o": torch.softmax(s, -1) @ inputs["v"].float().reshape(R, C)}


SPEC = KernelSpec(
    name="ops_dot_turned_beside_a_wide_product_kernel", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "v_ptr": "*bf16", "o_ptr": "*fp32",
               "R": "constexpr", "K": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "K": K, "C": C},
    args=[Arg("a", IN, "bfloat16", (R * K,)), Arg("b", IN, "bfloat16", (K * R,)),
          Arg("v", IN, "bfloat16", (R * C,)), Arg("o", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-2,
    # No statistic of the scores' rows is folded across the lanes.
    expect_ir={"2-target-independent.mlir": {"pytorchsim.distributed_reduction": 0}},
)
