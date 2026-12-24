"""Rows `pid * 64 - 3 + r` masked to the image's 0..99, the first load of a dot: the DMA starts at the row the
clamp's low names, and togcheck judges its footprint. Breaks if the load's semaphore number, a constant 0 the
matmul's loops start from too, counts them as waits, so the DMA is left unsized and the TOG refuses it."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

H, K, N, P, B, G = 100, 128, 128, 3, 64, 2


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_tog_low_beside_loops_from_zero(x_ptr, w_ptr, y_ptr, H: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                                            P: tl.constexpr, B: tl.constexpr):
        row = tl.program_id(0) * B + tl.arange(0, B)
        k, n = tl.arange(0, K), tl.arange(0, N)
        x = tl.load(x_ptr + (row - P)[:, None] * K + k[None, :],
                    mask=((row - P >= 0) & (row - P < H))[:, None], other=0.0)
        w = tl.load(w_ptr + k[:, None] * N + n[None, :])
        tl.store(y_ptr + row[:, None] * N + n[None, :], tl.dot(x, w))

    return mask_tog_low_beside_loops_from_zero


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H * K, generator=g).bfloat16(), "w": torch.randn(K * N, generator=g).bfloat16()}


def reference(inputs):
    import torch
    x = torch.zeros(G * B, K)
    x[P:P + H] = inputs["x"].float().reshape(H, K)
    return {"y": (x @ inputs["w"].float().reshape(K, N)).reshape(-1)}


SPEC = KernelSpec(
    name="mask_tog_low_beside_loops_from_zero", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*fp32", "H": "constexpr", "K": "constexpr",
               "N": "constexpr", "P": "constexpr", "B": "constexpr"},
    constexprs={"H": H, "K": K, "N": N, "P": P, "B": B},
    args=[Arg("x", IN, "bfloat16", (H * K,)), Arg("w", IN, "bfloat16", (K * N,)),
          Arg("y", OUT, "float32", (G * B * N,))],
    grid=(G,), grid_rule=False, reference=reference, make_inputs=make_inputs, expect_stage="togcheck",
)
