"""Decode attention's p @ v with v masked past the sequence's end, as vLLM's ragged paged attention masks each block's
v: v = where(k < n, v, 0) for a run-time n, and for a block that starts 64 rows in, where(k + 64 < n, v, 0); both
products read the same v. The rows past n hold NaN, so a product that took any of them is NaN.

WHAT IT PINS. On a target whose matrix unit takes weights masked past a run-time row (Target.K_BOUND_WEIGHTS, the
v6e's masked vmatprep), fold_row_mask_into_dot hands each dot v itself and its bound (n, and n - 64) as the dot's
k_bound, and lower_matmul zeroes each pushed register's rows at and past it: no select of v is left as a tile of
its own, and the two dots, one buffer of weights under two bounds, do not take each other's panels.

WHAT WOULD BREAK IT. A bound dropped by a pass that remakes the dot (its rows past n pushed as they are: NaN), the
offset left out of the second bound, a register's rows counted in words where a word packs two of them, or the
second dot taking the first's staged panel as its own (_follows by the buffer alone).

torch equivalent: p @ torch.where(arange(K)[:, None] < n, v, 0), p @ torch.where(arange(K)[:, None] + 64 < n, v, 0).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, K, D, LIVE, SHIFT = 4, 256, 128, 201, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_dot_k_bound_weights_kernel(p_ptr, v_ptr, n_ptr, o_ptr, r_ptr, M: tl.constexpr, K: tl.constexpr,
                                       D: tl.constexpr, SHIFT: tl.constexpr):
        rm, rk, rd = tl.arange(0, M), tl.arange(0, K), tl.arange(0, D)
        n = tl.load(n_ptr)
        p = tl.load(p_ptr + rm[:, None] * K + rk[None, :])
        v = tl.load(v_ptr + rk[:, None] * D + rd[None, :])
        o = tl.dot(p, tl.where((rk < n)[:, None], v, 0.0), out_dtype=tl.float32)
        r = tl.dot(p, tl.where((rk + SHIFT < n)[:, None], v, 0.0), out_dtype=tl.float32)
        tl.store(o_ptr + rm[:, None] * D + rd[None, :], o)
        tl.store(r_ptr + rm[:, None] * D + rd[None, :], r)

    return ops_dot_k_bound_weights_kernel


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
    name="ops_dot_k_bound_weights_kernel", kernel=kernel,
    signature={"p_ptr": "*bf16", "v_ptr": "*bf16", "n_ptr": "*i32", "o_ptr": "*fp32", "r_ptr": "*fp32",
               "M": "constexpr", "K": "constexpr", "D": "constexpr", "SHIFT": "constexpr"},
    constexprs={"M": M, "K": K, "D": D, "SHIFT": SHIFT},
    args=[Arg("p", IN, "bfloat16", (M, K)), Arg("v", IN, "bfloat16", (K, D)), Arg("n", IN, "int32", (1,)),
          Arg("o", OUT, "float32", (M, D)), Arg("r", OUT, "float32", (M, D))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-2, atol=1e-2,
    expect="pass",
    expect_ir={"08-transformed.mlir": {"arith.select": 0}},
)
