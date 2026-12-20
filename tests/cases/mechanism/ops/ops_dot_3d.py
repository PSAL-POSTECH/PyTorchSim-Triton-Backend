"""A 3-D tl.dot is a batched pytorchsim.dot, one [M,K]x[K,N] product per batch index; both targets walk the batch,
and the result equals torch.bmm of the operands rounded to bf16, the format the dot's operands take."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

B, M, N, K = 2, 16, 16, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_dot_3d(a_ptr, b_ptr, c_ptr, B: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
        bb = tl.arange(0, B)[:, None, None]
        m = tl.arange(0, M)[None, :, None]
        n = tl.arange(0, N)[None, None, :]
        k = tl.arange(0, K)
        a = tl.load(a_ptr + bb * M * K + m * K + k[None, None, :])
        b = tl.load(b_ptr + bb * K * N + k[None, :, None] * N + n)
        tl.store(c_ptr + bb * M * N + m * N + n, tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16)))

    return ops_dot_3d


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(B, M, K, generator=g).to(torch.bfloat16).to(torch.float32),
            "b": torch.randn(B, K, N, generator=g).to(torch.bfloat16).to(torch.float32)}


def reference(inputs):
    return {"c": inputs["a"] @ inputs["b"]}


SPEC = KernelSpec(
    name="ops_dot_3d", kernel=kernel,
    signature={"a_ptr": "*fp32", "b_ptr": "*fp32", "c_ptr": "*fp32",
               "B": "constexpr", "M": "constexpr", "N": "constexpr", "K": "constexpr"},
    constexprs={"B": B, "M": M, "N": N, "K": K},
    args=[Arg("a", IN, "float32", (B, M, K)), Arg("b", IN, "float32", (B, K, N)),
          Arg("c", OUT, "float32", (B, M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3
)
