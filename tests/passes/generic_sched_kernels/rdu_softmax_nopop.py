"""A softmax over the C*K rows of each of G groups, per lane, on two push/pop units: the reduce unit (max, then
sum) and the special-function unit (exp). Written mechanically: each pop right behind its pushes.
BROKEN ON PURPOSE (test of the scheduler's exit-occupancy check): a copy of rdu_softmax.py whose LAST group's second
reduce pop (the sum) is removed -- its four pushes close a group no pop takes, so the reduce unit is left holding one
result at the function's exit. The compile must fail; the values are not meant to be right."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

G, C, K, N = 8, 4, 64, 128   # a group is C*K/8 = 32 registers: the push's imm is log2 of that


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim

    @triton.jit
    def rdu_softmax_kernel(x_ptr, o_ptr, t_ptr, u_ptr, G: tl.constexpr, C: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
        offs = tl.arange(0, K)[:, None] * N + tl.arange(0, N)[None, :]
        r_offs = tl.arange(0, 2)[:, None] * N + tl.arange(0, N)[None, :]
        lane = tl.arange(0, N)
        for g in tl.static_range(G):
            for c in tl.static_range(C):
                x = tl.load(x_ptr + (g * C + c) * K * N + offs)
                pytorchsim.vcix("iv", opcode=3, imm=5, args=[x], layout=pytorchsim.lane_layout(1))
            r = pytorchsim.vcix("v.i", opcode=1, imm=0, args=[], layout=pytorchsim.lane_layout(1), out=(2, N), dtype=tl.float32)
            tl.store(t_ptr + g * 2 * N + r_offs, r)
            m = tl.load(t_ptr + g * 2 * N + N + lane)[None, :]
            for c in tl.static_range(C):
                x = tl.load(x_ptr + (g * C + c) * K * N + offs)
                e = tl.exp(x - m)
                tl.store(o_ptr + (g * C + c) * K * N + offs, e)
                pytorchsim.vcix("iv", opcode=3, imm=5, args=[e], layout=pytorchsim.lane_layout(1))
            if g < G - 1:
                r2 = pytorchsim.vcix("v.i", opcode=1, imm=0, args=[], layout=pytorchsim.lane_layout(1), out=(2, N), dtype=tl.float32)
                tl.store(u_ptr + g * 2 * N + r_offs, r2)
            s = tl.load(u_ptr + g * 2 * N + lane)[None, :]
            for c in tl.static_range(C):
                e = tl.load(o_ptr + (g * C + c) * K * N + offs)
                tl.store(o_ptr + (g * C + c) * K * N + offs, e / s)
    return rdu_softmax_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(G * C * K, N, generator=g, dtype=torch.float32)}


def reference(inputs):
    import torch
    x = inputs["x"].view(G, C * K, N)
    m = x.max(1, keepdim=True).values
    e = torch.exp(x - m)
    s = e.sum(1, keepdim=True)
    return {"o": (e / s).reshape(G * C * K, N).contiguous(),
            "t": torch.stack([x.sum(1), x.max(1).values], 1).reshape(G * 2, N).contiguous(),
            "u": torch.stack([e.sum(1), e.max(1).values], 1).reshape(G * 2, N).contiguous()}


SPEC = KernelSpec(
    name="rdu_softmax_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "t_ptr": "*fp32", "u_ptr": "*fp32",
               "G": "constexpr", "C": "constexpr", "K": "constexpr", "N": "constexpr"},
    constexprs={"G": G, "C": C, "K": K, "N": N},
    args=[Arg("x", IN, "float32", (G * C * K, N)), Arg("o", OUT, "float32", (G * C * K, N)),
          Arg("t", OUT, "float32", (G * 2, N)), Arg("u", OUT, "float32", (G * 2, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-3, atol=1e-3,
)
