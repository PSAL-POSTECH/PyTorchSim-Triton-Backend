"""The least of two dots, a row's least input added to one, rounded to bf16 for its store: the epilogue at the pops
reads a value made in front of its loop.

WHAT IT PINS. That value is as wide as the pops the epilogue was found at. It cannot be found again at the narrower ones
the rounding pack asks for, so the pops keep their width and the sum is rounded without the pack.

torch equivalent: torch.minimum(p @ v + x.amin(1, keepdim=True) / 2, p @ v).bfloat16().
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, K, N = 16, 32, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_dot_rounded_under_a_value_made_before_it_kernel(p_ptr, v_ptr, x_ptr, o_ptr, M: tl.constexpr,
                                                            K: tl.constexpr, N: tl.constexpr):
        m, k, n = tl.arange(0, M), tl.arange(0, K), tl.arange(0, N)
        p, v = tl.load(p_ptr + m[:, None] * K + k[None, :]), tl.load(v_ptr + k[:, None] * N + n[None, :])
        least = tl.min(tl.load(x_ptr + m[:, None] * N + n[None, :]), axis=1)
        a = tl.dot(p, v)
        b = tl.dot(p, v, acc=tl.broadcast_to(least[:, None] * 0.5, (M, N)))
        tl.store(o_ptr + m[:, None] * N + n[None, :], tl.minimum(b, a).to(tl.bfloat16))

    return ops_dot_rounded_under_a_value_made_before_it_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    draw = lambda *shape: torch.randint(-3, 4, shape, generator=g)
    return {"p": draw(M, K).to(torch.bfloat16), "v": draw(K, N).to(torch.bfloat16), "x": draw(M, N).to(torch.float32)}


def reference(inputs):
    import torch
    a = inputs["p"].float() @ inputs["v"].float()
    return {"o": torch.minimum(a + inputs["x"].amin(1, keepdim=True) * 0.5, a).to(torch.bfloat16)}


SPEC = KernelSpec(
    name="ops_dot_rounded_under_a_value_made_before_it_kernel", kernel=kernel,
    signature={"p_ptr": "*bf16", "v_ptr": "*bf16", "x_ptr": "*fp32", "o_ptr": "*bf16", "M": "constexpr",
               "K": "constexpr", "N": "constexpr"},
    constexprs={"M": M, "K": K, "N": N},
    args=[Arg("p", IN, "bfloat16", (M, K)), Arg("v", IN, "bfloat16", (K, N)), Arg("x", IN, "float32", (M, N)),
          Arg("o", OUT, "bfloat16", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
