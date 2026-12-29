"""A dot's result scaled by a value of the program's own columns, their offset computed from tl.program_id after the
dot: hoist-above-dots moves the load with its address. Breaks if an op the address needs stops the compile."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, K, N, G = 128, 128, 128, 2


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_epilogue_scale_of_the_program(a_ptr, b_ptr, s_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr,
                                                N: tl.constexpr):
        m, k, n = tl.arange(0, M), tl.arange(0, K), tl.arange(0, N)
        a = tl.load(a_ptr + m[:, None] * K + k[None, :])
        b = tl.load(b_ptr + k[:, None] * N + n[None, :])
        d = tl.dot(a, b)
        p = tl.program_id(0)
        s = tl.load(s_ptr + p * N + n)
        tl.store(y_ptr + p * M * N + m[:, None] * N + n[None, :], d * (1.0 / tl.sqrt(s))[None, :])

    return tile_gemm_epilogue_scale_of_the_program


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(M * K, generator=g).bfloat16(), "b": torch.randn(K * N, generator=g).bfloat16(),
            "s": torch.rand(G * N, generator=g) + 1}


def reference(inputs):
    d = inputs["a"].float().reshape(M, K) @ inputs["b"].float().reshape(K, N)
    return {"y": (d[None] / inputs["s"].reshape(G, 1, N).sqrt()).reshape(-1)}


SPEC = KernelSpec(
    name="tile_gemm_epilogue_scale_of_the_program", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "s_ptr": "*fp32", "y_ptr": "*fp32", "M": "constexpr",
               "K": "constexpr", "N": "constexpr"},
    constexprs={"M": M, "K": K, "N": N},
    args=[Arg("a", IN, "bfloat16", (M * K,)), Arg("b", IN, "bfloat16", (K * N,)), Arg("s", IN, "float32", (G * N,)),
          Arg("y", OUT, "float32", (G * M * N,))],
    grid=(G,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
)
