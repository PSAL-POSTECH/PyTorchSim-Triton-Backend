"""Dots on one square B, each reading what an op before it made or was still to overwrite. The values break if the store
of the first goes ahead of the load before it, if the panel the first left is taken for its transpose, or if the last
dot is computed with the one whose result it reads."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, INOUT, OUT

N = 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_dots_in_program_order(x_ptr, w_ptr, p_ptr, q_ptr, N: tl.constexpr):
        n = tl.arange(0, N)
        at = n[:, None] * N + n[None, :]
        w = tl.load(w_ptr + at)
        a = tl.dot(tl.load(x_ptr + at), w)
        old = tl.load(p_ptr + at)
        tl.store(p_ptr + at, a)
        b = tl.dot(old, tl.trans(w))
        tl.store(q_ptr + at, tl.dot(b, tl.trans(w)))

    return tile_gemm_dots_in_program_order


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    x, w, p = (torch.randn(N, N, generator=g).to(torch.bfloat16).float() for _ in range(3))
    return {"x": x, "w": w / 8, "p": p}


def reference(inputs):
    import torch
    w = inputs["w"]
    b = inputs["p"] @ w.T
    return {"p": inputs["x"] @ w, "q": b.to(torch.bfloat16).float() @ w.T}


SPEC = KernelSpec(
    name="tile_gemm_dots_in_program_order", kernel=kernel,
    signature={"x_ptr": "*fp32", "w_ptr": "*fp32", "p_ptr": "*fp32", "q_ptr": "*fp32", "N": "constexpr"},
    constexprs={"N": N},
    args=[Arg("x", IN, "float32", (N, N)), Arg("w", IN, "float32", (N, N)),
          Arg("p", INOUT, "float32", (N, N)), Arg("q", OUT, "float32", (N, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
)
