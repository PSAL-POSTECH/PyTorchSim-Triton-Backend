"""K beside V, loaded a trip ahead: a trip loads the next pair of tiles as one (N, 2) tile and carries its two halves,
each a part of the buffer the load made, not a buffer of its own. The trip's last act is to copy them into the carried
buffers (bufferize); without it a buffer's owner is decided at run time and the kernel is refused. Each trip stores
its V, so a transfer reads a carried buffer, which begins as a whole one (V's first tile is read again at the end) and
goes on as parts: refused if that leaves it a type that states no strides."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

T, M, N = 5, 256, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_carried_part_read_ahead_kernel(x_ptr, o_ptr, c_ptr, T: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
        r, c, two = tl.arange(0, M), tl.arange(0, N), tl.arange(0, 2)
        k, first = tl.split(tl.load(x_ptr + (r[:, None, None] * N + c[None, :, None]) * 2 + two[None, None, :]))
        v, acc = first, tl.zeros((M, N), dtype=tl.float32)
        for t in range(0, T):
            after = tl.where(t + 1 < T, t + 1, 0)
            pair = tl.load(x_ptr + ((after * M + r)[:, None, None] * N + c[None, :, None]) * 2 + two[None, None, :])
            k_next, v_next = tl.split(pair)
            acc = acc * 0.5 + tl.exp(k) * v
            tl.store(c_ptr + (t * M + r)[:, None] * N + c[None, :], v)
            k, v = k_next, v_next
        tl.store(o_ptr + r[:, None] * N + c[None, :], acc + first)

    return loop_carried_part_read_ahead_kernel


def make_inputs(torch, seed=0):
    return {"x": torch.randn(T * M, N, 2, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    import torch
    x = inputs["x"].view(T, M, N, 2)
    acc = torch.zeros(M, N)
    for t in range(T):
        acc = acc * 0.5 + torch.exp(x[t, ..., 0]) * x[t, ..., 1]
    return {"o": acc + x[0, ..., 1], "c": x[..., 1].reshape(T * M, N)}


SPEC = KernelSpec(
    name="loop_carried_part_read_ahead_kernel",
    kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "c_ptr": "*fp32", "T": "constexpr", "M": "constexpr", "N": "constexpr"},
    constexprs={"T": T, "M": M, "N": N},
    args=[Arg("x", IN, "float32", (T * M, N, 2)), Arg("o", OUT, "float32", (M, N)),
          Arg("c", OUT, "float32", (T * M, N))],
    grid=(1, 1, 1),
    reference=reference,
    make_inputs=make_inputs,
    rtol=1e-3, atol=1e-3,
)
