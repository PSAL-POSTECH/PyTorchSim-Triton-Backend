"""A tile whose every row starts as the sum of another tile's rows and that a loop updates. Breaks it: the sum, which
every lane holds, is read in the tile's place at each trip, not what the trip before wrote there."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, TRIPS, PROGRAMS = 32, 16, 3, 2


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_starts_from_a_row_sum_over_every_row_kernel(x_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr,
                                                         TRIPS: tl.constexpr):
        at = tl.program_id(0) * M * N + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
        r = tl.sum(tl.load(x_ptr + at), axis=0, keep_dims=True) + tl.zeros((M, N), dtype=tl.float32)
        for _ in range(TRIPS):
            r = r * 0.5 + 1.0
        tl.store(o_ptr + at, r)

    return loop_starts_from_a_row_sum_over_every_row_kernel


def make_inputs(torch, seed=0):
    return {"x": torch.randn((PROGRAMS, M, N), generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    r = inputs["x"].sum(1, keepdim=True).expand(PROGRAMS, M, N)
    for _ in range(TRIPS):
        r = r * 0.5 + 1.0
    return {"o": r.contiguous()}


SPEC = KernelSpec(
    name="loop_starts_from_a_row_sum_over_every_row_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "M": "constexpr", "N": "constexpr", "TRIPS": "constexpr"},
    constexprs={"M": M, "N": N, "TRIPS": TRIPS},
    args=[Arg("x", IN, "float32", (PROGRAMS, M, N)), Arg("o", OUT, "float32", (PROGRAMS, M, N))],
    grid=(PROGRAMS,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-4,
)
