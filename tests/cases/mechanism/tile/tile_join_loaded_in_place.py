"""Two loads joined row by row, the operand of a dot (a convolution kernel's two taps): each is loaded straight into its
half of the joined tile, each half whole lanes. Breaks if the two are loaded apart and copied into it."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, K, N = 64, 128, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_join_loaded_in_place(x_ptr, w_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
        m, k, n = tl.arange(0, M), tl.arange(0, K), tl.arange(0, N)
        at = m[:, None] * K + k[None, :]
        x = tl.cat(tl.load(x_ptr + at), tl.load(x_ptr + (at + K)), dim=1)
        w = tl.load(w_ptr + tl.arange(0, 2 * K)[:, None] * N + n[None, :])
        tl.store(y_ptr + m[:, None] * N + n[None, :], tl.dot(x, w))

    return tile_join_loaded_in_place


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((M + 1) * K, generator=g).bfloat16(), "w": torch.randn(2 * K * N, generator=g).bfloat16()}


def reference(inputs):
    import torch
    x = inputs["x"].float().reshape(M + 1, K)
    return {"y": (torch.cat([x[:-1], x[1:]], 1) @ inputs["w"].float().reshape(2 * K, N)).reshape(-1)}


SPEC = KernelSpec(
    name="tile_join_loaded_in_place", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*fp32", "M": "constexpr", "K": "constexpr",
               "N": "constexpr"},
    constexprs={"M": M, "K": K, "N": N},
    args=[Arg("x", IN, "bfloat16", ((M + 1) * K,)), Arg("w", IN, "bfloat16", (2 * K * N,)),
          Arg("y", OUT, "float32", (M * N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    expect_ir={"2-target-independent.mlir": {"affine.vector_load": 0}}, expect_stage="togcheck",
)
