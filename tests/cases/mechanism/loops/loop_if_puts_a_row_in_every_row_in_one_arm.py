"""A carried tile that one arm of a branch gives a row in its every row and the other arm updates. Breaks it: the
update reads the row, which the arm it is not in loaded, for the two arms write one buffer."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, STRIDE, TRIPS, PROGRAMS = 32, 16, 3, 3, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_if_puts_a_row_in_every_row_in_one_arm_kernel(x_ptr, y_ptr, o_ptr, stride, M: tl.constexpr,
                                                          N: tl.constexpr, TRIPS: tl.constexpr):
        pid, col = tl.program_id(0), tl.arange(0, N)[None, :]
        at = pid * M * N + tl.arange(0, M)[:, None] * N + col
        r = tl.load(y_ptr + at)
        for i in range(TRIPS):
            if i == pid:
                r = tl.load(x_ptr + pid * N * stride + col * stride) + tl.zeros((M, N), dtype=tl.float32)
            else:
                r = r * 0.5 + 1.0
        tl.store(o_ptr + at, r)

    return loop_if_puts_a_row_in_every_row_in_one_arm_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((PROGRAMS, N, STRIDE), generator=g), "y": torch.randn((PROGRAMS, M, N), generator=g)}


def reference(inputs):
    o = inputs["y"].clone()
    for pid in range(PROGRAMS):
        for i in range(TRIPS):
            o[pid] = inputs["x"][pid, :, 0].expand(M, N) if i == pid else o[pid] * 0.5 + 1.0
    return {"o": o}


SPEC = KernelSpec(
    name="loop_if_puts_a_row_in_every_row_in_one_arm_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "o_ptr": "*fp32", "stride": "i32", "M": "constexpr",
               "N": "constexpr", "TRIPS": "constexpr"},
    constexprs={"M": M, "N": N, "TRIPS": TRIPS},
    args=[Arg("x", IN, "float32", (PROGRAMS, N, STRIDE)), Arg("y", IN, "float32", (PROGRAMS, M, N)),
          Arg("o", OUT, "float32", (PROGRAMS, M, N))],
    grid=(PROGRAMS,), reference=reference, make_inputs=make_inputs,
    extra={"scalar_args": [("stride", "int32_t")], "scalar_values": {"stride": STRIDE}},
)
