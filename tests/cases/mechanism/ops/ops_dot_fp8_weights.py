"""Decode attention's two products over an 8-bit KV tile: q @ k.T with k widened, and p @ v with v masked in its
own 8-bit type and widened.

WHAT IT PINS. On a target whose matrix unit takes 8-bit float weights under bf16 inputs (Target.FP8_WEIGHTS, the
v6e's vmatpush3.f8e4m3b11.bf16), fold_widen_into_dot hands each dot the 8-bit tile its extf widened -- through
the transpose for k, past nothing for v, whose select stays in the 8-bit type -- and lower_matmul pushes it in
E4M3 words while the inputs stream as bf16. No 8-bit float is widened on the vector unit.

WHAT WOULD BREAK IT. Weights pushed in the inputs' format read four E4M3 bytes as two bf16; a select's zero in the
8-bit type refused as a constant the compiler would round (fp8_to_zvfp8's _is_zero, which reads a dense 8-bit
splat by its splat value).

torch equivalent: q @ k.float().t(), and p @ torch.where(live, v, 0).float().

The widening of an 8-bit KV tile is the matrix unit's, as the v6e's.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, D, LIVE = 8, 256, 128, 200


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_dot_fp8_weights_kernel(q_ptr, k_ptr, p_ptr, v_ptr, s_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr,
                                   D: tl.constexpr, LIVE: tl.constexpr):
        rm, rn, rd = tl.arange(0, M), tl.arange(0, N), tl.arange(0, D)
        q = tl.load(q_ptr + rm[:, None] * D + rd[None, :])
        k = tl.load(k_ptr + rn[:, None] * D + rd[None, :])
        tl.store(s_ptr + rm[:, None] * N + rn[None, :],
                 tl.dot(q, tl.trans(k.to(tl.bfloat16)), out_dtype=tl.float32))
        p = tl.load(p_ptr + rm[:, None] * N + rn[None, :])
        v = tl.load(v_ptr + rn[:, None] * D + rd[None, :])
        v = tl.where(rn[:, None] < LIVE, v, 0.0)
        tl.store(o_ptr + rm[:, None] * D + rd[None, :], tl.dot(p, v.to(tl.bfloat16), out_dtype=tl.float32))

    return ops_dot_fp8_weights_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"q": torch.randn(M, D, generator=g).to(torch.bfloat16),
            "k": torch.randn(N, D, generator=g).to(torch.float8_e4m3fn),
            "p": torch.rand(M, N, generator=g).to(torch.bfloat16),
            "v": torch.randn(N, D, generator=g).to(torch.float8_e4m3fn)}


def reference(inputs):
    import torch
    live = (torch.arange(N) < LIVE)[:, None]
    v = torch.where(live, inputs["v"].float(), torch.zeros(()))
    return {"s": inputs["q"].float() @ inputs["k"].float().t(), "o": inputs["p"].float() @ v}


SPEC = KernelSpec(
    name="ops_dot_fp8_weights_kernel", kernel=kernel,
    signature={"q_ptr": "*bf16", "k_ptr": "*fp8e4nv", "p_ptr": "*bf16", "v_ptr": "*fp8e4nv", "s_ptr": "*fp32",
               "o_ptr": "*fp32", "M": "constexpr", "N": "constexpr", "D": "constexpr", "LIVE": "constexpr"},
    constexprs={"M": M, "N": N, "D": D, "LIVE": LIVE},
    args=[Arg("q", IN, "bfloat16", (M, D)), Arg("k", IN, "float8_e4m3fn", (N, D)),
          Arg("p", IN, "bfloat16", (M, N)), Arg("v", IN, "float8_e4m3fn", (N, D)),
          Arg("s", OUT, "float32", (M, N)), Arg("o", OUT, "float32", (M, D))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-3, atol=1e-3,
    expect="pass",
    # Neither widening of an 8-bit float on the vector unit: misc.unpack_b11 (vcix.v.iv opcode 2, 10), vfwcvt.
    expect_ir_on={"tpuv6e": {"09-custom.mlir": {"imm = 10 : i32, opcode = 2": 0}, "11-kernel.s": {"vfwcvt.f.f.v": 0}}},
)
