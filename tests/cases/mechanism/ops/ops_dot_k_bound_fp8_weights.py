"""Decode attention's p @ v over an 8-bit KV tile with v masked past the sequence's end in its own 8-bit type, as
vLLM's ragged paged attention masks an E4M3 block: where(k < n, v, 0) widened to bf16, for a run-time n that ends
inside a word of four E4M3 rows. The rows past n hold NaN.

WHAT IT PINS. tts_to_pytorchsim hands the dot the 8-bit select, then the 8-bit tile and n as its k_bound; the
v6e's lower_dot keeps, of the word n falls inside, only its rows below n (one of four here), in the words the unit
takes four E4M3 rows a word: a masked vmatprep's (vmatprep.subr.msk) and a select of the pushed register.

WHAT WOULD BREAK IT. The word n falls inside kept whole (its three rows past n are NaN) or dropped whole (its row
before n lost), a row's place in the word counted from the wrong end, or the bound left on a dot whose widen was
not folded.

torch equivalent: p @ torch.where(arange(K)[:, None] < n, v, 0).float().
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, K, D, LIVE = 4, 256, 128, 201


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_dot_k_bound_fp8_weights_kernel(p_ptr, v_ptr, n_ptr, o_ptr, M: tl.constexpr, K: tl.constexpr,
                                           D: tl.constexpr):
        rm, rk, rd = tl.arange(0, M), tl.arange(0, K), tl.arange(0, D)
        n = tl.load(n_ptr)
        p = tl.load(p_ptr + rm[:, None] * K + rk[None, :])
        v = tl.load(v_ptr + rk[:, None] * D + rd[None, :])
        v = tl.where((rk < n)[:, None], v, 0.0)
        tl.store(o_ptr + rm[:, None] * D + rd[None, :], tl.dot(p, v.to(tl.bfloat16), out_dtype=tl.float32))

    return ops_dot_k_bound_fp8_weights_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(K, D, generator=g)
    v[LIVE:] = float("nan")
    return {"p": torch.rand(M, K, generator=g).to(torch.bfloat16), "v": v.to(torch.float8_e4m3fn),
            "n": torch.tensor([LIVE], dtype=torch.int32)}


def reference(inputs):
    import torch
    k = torch.arange(K)[:, None]
    return {"o": inputs["p"].float() @ torch.where(k < LIVE, inputs["v"].float(), torch.zeros(()))}


SPEC = KernelSpec(
    name="ops_dot_k_bound_fp8_weights_kernel", kernel=kernel,
    signature={"p_ptr": "*bf16", "v_ptr": "*fp8e4nv", "n_ptr": "*i32", "o_ptr": "*fp32",
               "M": "constexpr", "K": "constexpr", "D": "constexpr"},
    constexprs={"M": M, "K": K, "D": D},
    args=[Arg("p", IN, "bfloat16", (M, K)), Arg("v", IN, "float8_e4m3fn", (K, D)), Arg("n", IN, "int32", (1,)),
          Arg("o", OUT, "float32", (M, D))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-2, atol=1e-2,
    expect="pass",
    expect_ir={"2-target-independent.mlir": {"arith.select": 0, "arith.extf": 0}},
)
