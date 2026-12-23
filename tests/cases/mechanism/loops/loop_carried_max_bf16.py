"""Two heads' online softmax over the rows of x: both maxes are carried in bf16 from one initial value and read by
nothing after the loop, and a decay reads the max of the trip before after the new one is made. The value a trip
yields may take the carried one's buffer only once nothing in the trip reads the old value any more (bufferize)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

H, T, M, N = 2, 6, 256, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def step(x, m, l, acc):
        new = tl.maximum(m, tl.max(x, axis=1).to(tl.bfloat16)).to(tl.bfloat16)
        p = tl.exp(x - new[:, None].to(tl.float32))
        a = tl.exp(m.to(tl.float32) - new.to(tl.float32))
        return new, a * l + tl.sum(p, axis=1), a[:, None] * acc + p * x

    @triton.jit
    def loop_carried_max_bf16_kernel(x_ptr, l_ptr, o_ptr, T: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
        r, c = tl.arange(0, M), tl.arange(0, N)
        low = tl.full((M,), -1.0e30, dtype=tl.bfloat16)
        none, zero = tl.zeros((M,), dtype=tl.float32), tl.zeros((M, N), dtype=tl.float32)
        m0, l0, o0 = low, none, zero
        m1, l1, o1 = low, none, zero
        for t in range(0, T):
            at = (t * M + r)[:, None] * N + c[None, :]
            m0, l0, o0 = step(tl.load(x_ptr + at), m0, l0, o0)
            m1, l1, o1 = step(tl.load(x_ptr + T * M * N + at), m1, l1, o1)
        tl.store(l_ptr + r, l0)
        tl.store(l_ptr + M + r, l1)
        tl.store(o_ptr + r[:, None] * N + c[None, :], o0)
        tl.store(o_ptr + (M + r)[:, None] * N + c[None, :], o1)

    return loop_carried_max_bf16_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": (torch.randn(H, T, M, N, generator=g) + torch.arange(T)[:, None, None] * 0.5).view(H * T * M, N)}


def reference(inputs):
    import torch
    x = inputs["x"].view(H, T, M, N)
    m, l, acc = torch.full((H, M), -1.0e30), torch.zeros(H, M), torch.zeros(H, M, N)
    for t in range(T):
        new = torch.maximum(m, x[:, t].max(dim=-1).values.to(torch.bfloat16).float())
        a, p = torch.exp(m - new), torch.exp(x[:, t] - new[..., None])
        l, acc, m = a * l + p.sum(dim=-1), a[..., None] * acc + p * x[:, t], new
    return {"l": l.view(-1), "o": acc.view(H * M, N)}


SPEC = KernelSpec(
    name="loop_carried_max_bf16_kernel",
    kernel=kernel,
    signature={"x_ptr": "*fp32", "l_ptr": "*fp32", "o_ptr": "*fp32", "T": "constexpr", "M": "constexpr",
               "N": "constexpr"},
    constexprs={"T": T, "M": M, "N": N},
    args=[Arg("x", IN, "float32", (H * T * M, N)), Arg("l", OUT, "float32", (H * M,)),
          Arg("o", OUT, "float32", (H * M, N))],
    grid=(1, 1, 1),
    reference=reference,
    make_inputs=make_inputs,
    rtol=1e-3, atol=1e-3,
)
