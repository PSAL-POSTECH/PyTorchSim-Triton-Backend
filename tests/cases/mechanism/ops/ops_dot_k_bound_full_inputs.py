"""Prefill attention's p @ v with v masked past the sequence's end: as ops_dot_k_bound_weights, of 128 rows of p, which
fill the registers the weights are pushed in, so the weights' pushes and the inputs' are of one width.

WHAT IT PINS. A bounded dot whose weights unit is the inputs' own unit (lower_dot's _weights_unit hands `u` back)
keeps the last K tile's row count beside the bound's row numbers.

WHAT WOULD BREAK IT. The row numbers held under the row count's name: the lowering then adds a vector to an int and
stops with a TypeError.

torch equivalent: p @ torch.where(arange(K)[:, None] < n, v, 0), p @ torch.where(arange(K)[:, None] + 64 < n, v, 0).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, K, D, LIVE, SHIFT = 128, 256, 128, 201, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_dot_k_bound_full_inputs_kernel(p_ptr, v_ptr, n_ptr, o_ptr, r_ptr, M: tl.constexpr, K: tl.constexpr,
                                           D: tl.constexpr, SHIFT: tl.constexpr):
        rm, rk, rd = tl.arange(0, M), tl.arange(0, K), tl.arange(0, D)
        n = tl.load(n_ptr)
        p = tl.load(p_ptr + rm[:, None] * K + rk[None, :])
        v = tl.load(v_ptr + rk[:, None] * D + rd[None, :])
        o = tl.dot(p, tl.where((rk < n)[:, None], v, 0.0), out_dtype=tl.float32)
        r = tl.dot(p, tl.where((rk + SHIFT < n)[:, None], v, 0.0), out_dtype=tl.float32)
        tl.store(o_ptr + rm[:, None] * D + rd[None, :], o)
        tl.store(r_ptr + rm[:, None] * D + rd[None, :], r)

    return ops_dot_k_bound_full_inputs_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(K, D, generator=g)
    v[LIVE:] = float("nan")
    return {"p": torch.rand(M, K, generator=g).to(torch.bfloat16), "v": v.to(torch.bfloat16),
            "n": torch.tensor([LIVE], dtype=torch.int32)}


def reference(inputs):
    import torch
    k = torch.arange(K)[:, None]
    p, v = inputs["p"].float(), inputs["v"].float()
    return {"o": p @ torch.where(k < LIVE, v, torch.zeros(())),
            "r": p @ torch.where(k + SHIFT < LIVE, v, torch.zeros(()))}


SPEC = KernelSpec(
    name="ops_dot_k_bound_full_inputs_kernel", kernel=kernel,
    signature={"p_ptr": "*bf16", "v_ptr": "*bf16", "n_ptr": "*i32", "o_ptr": "*fp32", "r_ptr": "*fp32",
               "M": "constexpr", "K": "constexpr", "D": "constexpr", "SHIFT": "constexpr"},
    constexprs={"M": M, "K": K, "D": D, "SHIFT": SHIFT},
    args=[Arg("p", IN, "bfloat16", (M, K)), Arg("v", IN, "bfloat16", (K, D)), Arg("n", IN, "int32", (1,)),
          Arg("o", OUT, "float32", (M, D)), Arg("r", OUT, "float32", (M, D))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-2, atol=1e-2,
    expect="pass",
    expect_ir={"2-target-independent.mlir": {"arith.select": 0}},
)
