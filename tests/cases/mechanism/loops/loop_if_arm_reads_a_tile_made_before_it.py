"""One arm of a branch makes two tiles of one made before the branch, an integer one and one of that tile's type; the
other arm keeps the two that were loaded. Breaks it: an op of the arm in the loop that makes the tile, for a branch
that makes nothing is a select of two tiles, which no pass lowers."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N, G = 64, 2


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_if_arm_reads_a_tile_made_before_it_kernel(x_ptr, k_ptr, t_ptr, o_ptr, p_ptr, N: tl.constexpr):
        pid = tl.program_id(0)
        at = pid * N + tl.arange(0, N)
        x, k = tl.load(x_ptr + at), tl.load(k_ptr + at)
        t = x * 2.0 + 1.0
        if pid == 0:
            x = tl.maximum(x, t)
            k = tl.where(t > 0.0, 1, k)
        tl.store(t_ptr + at, t)
        tl.store(o_ptr + at, x)
        tl.store(p_ptr + at, k)

    return loop_if_arm_reads_a_tile_made_before_it_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(G * N, generator=g), "k": torch.arange(2, 2 + G * N, dtype=torch.int32)}


def reference(inputs):
    import torch
    x, k = inputs["x"], inputs["k"]
    t, first = x * 2.0 + 1.0, torch.arange(G * N) < N
    return {"t": t, "o": torch.where(first, torch.maximum(x, t), x),
            "p": torch.where(first & (t > 0.0), torch.ones_like(k), k)}


SPEC = KernelSpec(
    name="loop_if_arm_reads_a_tile_made_before_it_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "k_ptr": "*i32", "t_ptr": "*fp32", "o_ptr": "*fp32", "p_ptr": "*i32",
               "N": "constexpr"},
    constexprs={"N": N},
    args=[Arg("x", IN, "float32", (G * N,)), Arg("k", IN, "int32", (G * N,)), Arg("t", OUT, "float32", (G * N,)),
          Arg("o", OUT, "float32", (G * N,)), Arg("p", OUT, "int32", (G * N,))],
    grid=(G,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
