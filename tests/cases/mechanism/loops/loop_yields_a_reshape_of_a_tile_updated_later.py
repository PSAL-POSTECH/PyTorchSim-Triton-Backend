"""A trip yields a tile in another shape and goes on to update it: what it yields keeps the value it had. Breaks it: the
update written over that tile, whose later read is known by way of the reshape alone."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N, TRIPS = 64, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_yields_a_reshape_of_a_tile_updated_later_kernel(x_ptr, y_ptr, o_ptr, s_ptr, N: tl.constexpr,
                                                             TRIPS: tl.constexpr):
        at = tl.arange(0, N)[:, None] * N + tl.arange(0, N)[None, :]
        a = tl.load(x_ptr + at)[:, None, :]
        s = tl.zeros((N, N), dtype=tl.float32)
        for i in range(TRIPS):
            c = tl.reshape(a, (N, N)) * 0.5 + 1.0
            a = c[:, None, :]
            for j in range(2):
                c = c + tl.load(y_ptr + (i + j) * N * N + at)
            s = s + c
        tl.store(o_ptr + at, tl.reshape(a, (N, N)))
        tl.store(s_ptr + at, s)

    return loop_yields_a_reshape_of_a_tile_updated_later_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(N * N, generator=g), "y": torch.randn((TRIPS + 1) * N * N, generator=g)}


def reference(inputs):
    import torch
    a, y, s = inputs["x"], inputs["y"].reshape(TRIPS + 1, N * N), torch.zeros(N * N)
    for i in range(TRIPS):
        a = a * 0.5 + 1.0
        s = s + (a + y[i] + y[i + 1])
    return {"o": a, "s": s}


SPEC = KernelSpec(
    name="loop_yields_a_reshape_of_a_tile_updated_later_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "o_ptr": "*fp32", "s_ptr": "*fp32", "N": "constexpr",
               "TRIPS": "constexpr"},
    constexprs={"N": N, "TRIPS": TRIPS},
    args=[Arg("x", IN, "float32", (N * N,)), Arg("y", IN, "float32", ((TRIPS + 1) * N * N,)),
          Arg("o", OUT, "float32", (N * N,)), Arg("s", OUT, "float32", (N * N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-5, atol=1e-5,
)
