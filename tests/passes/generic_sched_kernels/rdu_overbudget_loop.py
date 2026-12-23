"""BROKEN ON PURPOSE ("budget exceeded", loop form): as rdu_overbudget.py, but the pushes and the pops are
two runtime loops (range, not static_range), so no scheduler can move a pop between the pushes.
Original note: the reduce unit (rdu, tools/sched_oracle/rdu_model/rdu.hpp) driven through the generic
vcix call with ALL G groups pushed before the first pop. The declaration's budget is rdu_result_entries closed groups
(rdu96: 4); G groups are held at once. With G = 16 the tree and the input queue fill too: the push of a later group
waits for room only a pop behind it can make -- a deadlock. Pushes as in rdu_softmax.py: C pushes of a [K, N] f32
tile close one group (imm 5: 32 registers a group)."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

G, C, K, N = 16, 4, 64, 128


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim

    @triton.jit
    def rdu_overbudget_loop_kernel(x_ptr, t_ptr, G: tl.constexpr, C: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
        offs = tl.arange(0, K)[:, None] * N + tl.arange(0, N)[None, :]
        r_offs = tl.arange(0, 2)[:, None] * N + tl.arange(0, N)[None, :]
        for g in range(G):
            for c in tl.static_range(C):
                x = tl.load(x_ptr + (g * C + c) * K * N + offs)
                pytorchsim.vcix("iv", opcode=3, imm=5, args=[x], layout=pytorchsim.lane_layout(1))
        for g in range(G):
            r = pytorchsim.vcix("v.i", opcode=1, imm=0, args=[], layout=pytorchsim.lane_layout(1), out=(2, N), dtype=tl.float32)
            tl.store(t_ptr + g * 2 * N + r_offs, r)
    return rdu_overbudget_loop_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(G * C * K, N, generator=g, dtype=torch.float32)}


def reference(inputs):
    import torch
    x = inputs["x"].view(G, C * K, N)
    return {"t": torch.stack([x.sum(1), x.max(1).values], 1).reshape(G * 2, N).contiguous()}


SPEC = KernelSpec(
    name="rdu_overbudget_loop_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "t_ptr": "*fp32", "G": "constexpr", "C": "constexpr", "K": "constexpr", "N": "constexpr"},
    constexprs={"G": G, "C": C, "K": K, "N": N},
    args=[Arg("x", IN, "float32", (G * C * K, N)), Arg("t", OUT, "float32", (G * 2, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-3, atol=1e-3,
)
