"""A row in every row of a tile, stored doubled, then updated by as many trips as the program's number, then stored.
Breaks it: program 0's loop runs no trip, and a tile that the loop alone writes holds nothing."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, STRIDE, PROGRAMS = 32, 16, 3, 3


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_of_no_trips_over_a_row_in_every_row_kernel(x_ptr, d_ptr, o_ptr, stride, M: tl.constexpr, N: tl.constexpr):
        pid, col = tl.program_id(0), tl.arange(0, N)[None, :]
        at = pid * M * N + tl.arange(0, M)[:, None] * N + col
        r = tl.load(x_ptr + pid * N * stride + col * stride) + tl.zeros((M, N), dtype=tl.float32)
        tl.store(d_ptr + at, r * 2.0)
        for _ in range(pid):
            r = r * 0.5 + 1.0
        tl.store(o_ptr + at, r)

    return loop_of_no_trips_over_a_row_in_every_row_kernel


def make_inputs(torch, seed=0):
    return {"x": torch.randn((PROGRAMS, N, STRIDE), generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    r = inputs["x"][:, None, :, 0].expand(PROGRAMS, M, N).contiguous()
    o = r.clone()
    for pid in range(PROGRAMS):
        for _ in range(pid):
            o[pid] = o[pid] * 0.5 + 1.0
    return {"d": r * 2.0, "o": o}


SPEC = KernelSpec(
    name="loop_of_no_trips_over_a_row_in_every_row_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "d_ptr": "*fp32", "o_ptr": "*fp32", "stride": "i32", "M": "constexpr",
               "N": "constexpr"},
    constexprs={"M": M, "N": N},
    args=[Arg("x", IN, "float32", (PROGRAMS, N, STRIDE)), Arg("d", OUT, "float32", (PROGRAMS, M, N)),
          Arg("o", OUT, "float32", (PROGRAMS, M, N))],
    grid=(PROGRAMS,), reference=reference, make_inputs=make_inputs,
    extra={"scalar_args": [("stride", "int32_t")], "scalar_values": {"stride": STRIDE}},
)
