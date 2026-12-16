"""CONTROL (not broken) for rdu_overbudget.py: the same pushes, each group popped right behind its pushes (1 group held)."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

G, C, K, N = 16, 4, 64, 128


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim

    @triton.jit
    def rdu_inbudget_kernel(x_ptr, t_ptr, G: tl.constexpr, C: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
        offs = tl.arange(0, K)[:, None] * N + tl.arange(0, N)[None, :]
        r_offs = tl.arange(0, 2)[:, None] * N + tl.arange(0, N)[None, :]
        for g in tl.static_range(G):
            for c in tl.static_range(C):
                x = tl.load(x_ptr + (g * C + c) * K * N + offs)
                pytorchsim.vcix("iv", opcode=3, imm=5, args=[x], layout=pytorchsim.lane_layout(1))
            r = pytorchsim.vcix("v.i", opcode=1, imm=0, args=[], layout=pytorchsim.lane_layout(1), out=(2, N), dtype=tl.float32)
            tl.store(t_ptr + g * 2 * N + r_offs, r)
    return rdu_inbudget_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(G * C * K, N, generator=g, dtype=torch.float32)}


def reference(inputs):
    import torch
    x = inputs["x"].view(G, C * K, N)
    return {"t": torch.stack([x.sum(1), x.max(1).values], 1).reshape(G * 2, N).contiguous()}


SPEC = KernelSpec(
    name="rdu_inbudget_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "t_ptr": "*fp32", "G": "constexpr", "C": "constexpr", "K": "constexpr", "N": "constexpr"},
    constexprs={"G": G, "C": C, "K": K, "N": N},
    args=[Arg("x", IN, "float32", (G * C * K, N)), Arg("t", OUT, "float32", (G * 2, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-3, atol=1e-3,
)
