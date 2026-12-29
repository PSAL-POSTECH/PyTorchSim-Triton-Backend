"""loop_decayed_state_joins_its_dot with more rows of v than the matrix unit holds at once: the sums over the first rows
wait in the scratchpad, and the pops behind the last rows add the decayed state. Breaks if the zeros the sums start
from are stored (expect_ir) or the state is added more than once (values)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

C, N, M, K = 2, 256, 128, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_decayed_state_added_at_the_last_pops(p_ptr, v_ptr, d_ptr, o_ptr, C: tl.constexpr, N: tl.constexpr,
                                                  M: tl.constexpr, K: tl.constexpr):
        n, m, k = tl.arange(0, N), tl.arange(0, M), tl.arange(0, K)
        acc = tl.zeros((N, M), dtype=tl.bfloat16)
        for c in range(C):
            p = tl.load(p_ptr + (c * N + n[:, None]) * K + k[None, :])
            v = tl.load(v_ptr + (c * K + k[:, None]) * M + m[None, :])
            d = tl.load(d_ptr + (c * N + n[:, None]) * M + m[None, :])
            acc = (acc.to(tl.float32) * d.to(tl.float32) + tl.dot(p, v, out_dtype=tl.float32)).to(tl.bfloat16)
        tl.store(o_ptr + n[:, None] * M + m[None, :], acc)

    return loop_decayed_state_added_at_the_last_pops


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"p": torch.rand(C, N, K, generator=g).div(K).to(torch.bfloat16),
            "v": torch.randn(C, K, M, generator=g).to(torch.bfloat16),
            "d": torch.rand(C, N, M, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    acc = torch.zeros(N, M)
    for p, v, d in zip(inputs["p"], inputs["v"], inputs["d"]):
        acc = (acc * d.float() + p.float() @ v.float()).to(torch.bfloat16).float()
    return {"o": acc.to(torch.bfloat16)}


SPEC = KernelSpec(
    name="loop_decayed_state_added_at_the_last_pops", kernel=kernel,
    signature={"p_ptr": "*bf16", "v_ptr": "*bf16", "d_ptr": "*bf16", "o_ptr": "*bf16",
               "C": "constexpr", "N": "constexpr", "M": "constexpr", "K": "constexpr"},
    constexprs={"C": C, "N": N, "M": M, "K": K},
    args=[Arg("p", IN, "bfloat16", (C, N, K)), Arg("v", IN, "bfloat16", (C, K, M)),
          Arg("d", IN, "bfloat16", (C, N, M)), Arg("o", OUT, "bfloat16", (N, M))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-3,
    # THE ZEROS BEFORE THE FIRST TRIP ARE ALL A LOOP STORES: the sums that wait are written by pops.
    expect_ir={"passes/3-target-specific/04-tpu-lower-dot.mlir": {"affine.vector_store": 1}},
)
