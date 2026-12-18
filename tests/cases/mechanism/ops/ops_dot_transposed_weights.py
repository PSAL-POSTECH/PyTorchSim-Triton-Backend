"""A dot whose B is a transposed tile: q @ k.T, the scores of a decode attention over a run of tokens.

WHAT IT PINS. On a target whose matrix unit pushes weights transposed (Target.TRANSPOSED_WEIGHTS, the v6e's
vmatpush.xpose), the anchor keeps the transposed tile's K on the lanes -- k as it was loaded, a token's row of
D across the lanes -- and lower_matmul pushes it transposed: a lane a depth, a register's rows the columns.
Two shapes: K 128 with N 512, two N pairs (the upper depth under each vmatprep zeros), and K 256 with N 256,
the upper K tile under the vmatprep. No push of either is a plain one (PLAIN_PUSH).

WHAT WOULD BREAK IT. A transposed push staged as a plain one reads k's rows as columns, and spike answers the
wrong scores; a column half or a vmatprep's K tile taken from the wrong place in the bank moves whole blocks
of them.

torch equivalent: q @ k.t().

A transposed B pushed transposed: K stays on the lanes, the unit turns it.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M = 8
SHAPES = ((128, 512), (256, 256))


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_dot_transposed_weights_kernel(q_ptr, k_ptr, o_ptr, q2_ptr, k2_ptr, o2_ptr, M: tl.constexpr,
                                          K: tl.constexpr, N: tl.constexpr, K2: tl.constexpr,
                                          N2: tl.constexpr):
        rm = tl.arange(0, M)
        rk, rn = tl.arange(0, K), tl.arange(0, N)
        q = tl.load(q_ptr + rm[:, None] * K + rk[None, :])
        k = tl.load(k_ptr + rn[:, None] * K + rk[None, :])
        tl.store(o_ptr + rm[:, None] * N + rn[None, :], tl.dot(q, tl.trans(k), out_dtype=tl.float32))
        rk2, rn2 = tl.arange(0, K2), tl.arange(0, N2)
        q2 = tl.load(q2_ptr + rm[:, None] * K2 + rk2[None, :])
        k2 = tl.load(k2_ptr + rn2[:, None] * K2 + rk2[None, :])
        tl.store(o2_ptr + rm[:, None] * N2 + rn2[None, :], tl.dot(q2, tl.trans(k2), out_dtype=tl.float32))

    return ops_dot_transposed_weights_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    (k1, n1), (k2, n2) = SHAPES
    return {"q": torch.randn(M, k1, generator=g).to(torch.bfloat16),
            "k": torch.randn(n1, k1, generator=g).to(torch.bfloat16),
            "q2": torch.randn(M, k2, generator=g).to(torch.bfloat16),
            "k2": torch.randn(n2, k2, generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"o": inputs["q"].float() @ inputs["k"].float().t(),
            "o2": inputs["q2"].float() @ inputs["k2"].float().t()}


(_K, _N), (_K2, _N2) = SHAPES
#: A vmatpush (vcix.iv opcode 1) of bf16 weights that are not transposed: format 3 with the half of the depth it stages,
#: 8 or 16 (-13 as the signed five-bit immediate). A transposed one has the bit 4 beside them.
PLAIN_PUSH = ("imm = 11 : i64, opcode = 1", "imm = -13 : i64, opcode = 1")
SPEC = KernelSpec(
    name="ops_dot_transposed_weights_kernel", kernel=kernel,
    signature={"q_ptr": "*bf16", "k_ptr": "*bf16", "o_ptr": "*fp32", "q2_ptr": "*bf16", "k2_ptr": "*bf16",
               "o2_ptr": "*fp32", "M": "constexpr", "K": "constexpr", "N": "constexpr", "K2": "constexpr",
               "N2": "constexpr"},
    constexprs={"M": M, "K": _K, "N": _N, "K2": _K2, "N2": _N2},
    args=[Arg("q", IN, "bfloat16", (M, _K)), Arg("k", IN, "bfloat16", (_N, _K)), Arg("o", OUT, "float32", (M, _N)),
          Arg("q2", IN, "bfloat16", (M, _K2)), Arg("k2", IN, "bfloat16", (_N2, _K2)),
          Arg("o2", OUT, "float32", (M, _N2))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-3, atol=1e-3,
    expect="pass",
    expect_ir_on={"tpuv6e": {"09-custom.mlir": {PLAIN_PUSH: 0}}},
)
