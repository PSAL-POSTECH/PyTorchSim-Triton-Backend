"""Loads whose mask ands one condition for every element with a loaded tile, or with a loaded flag of each row. Breaks
it: an `and` that goes on where only one side is a range reads the whole tile, or has no extents to go on with."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, C, PROGRAMS, N, OTHER = 32, 16, 2, 1, 7.0


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_one_condition_beside_a_loaded_mask_kernel(x_ptr, m_ptr, f_ptr, o_ptr, s_ptr, n, R: tl.constexpr,
                                                       C: tl.constexpr, OTHER: tl.constexpr):
        pid = tl.program_id(0)
        row = pid * R + tl.arange(0, R)[:, None]
        at = row * C + tl.arange(0, C)[None, :]
        m = tl.load(m_ptr + at)
        flag = tl.load(f_ptr + row)
        tl.store(o_ptr + at, tl.load(x_ptr + at, mask=(pid < n) & (m > 0), other=OTHER))
        tl.store(s_ptr + at, tl.load(x_ptr + at, mask=(flag > 0) & (pid < n), other=OTHER))

    return mask_one_condition_beside_a_loaded_mask_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((PROGRAMS * R, C), generator=g),
            "m": torch.randint(-2, 3, (PROGRAMS * R, C), generator=g, dtype=torch.int32),
            "f": torch.randint(0, 2, (PROGRAMS * R,), generator=g, dtype=torch.int32)}


def reference(inputs):
    import torch
    first = torch.arange(PROGRAMS * R)[:, None] < N * R
    other = torch.full_like(inputs["x"], OTHER)
    return {"o": torch.where(first & (inputs["m"] > 0), inputs["x"], other),
            "s": torch.where(first & (inputs["f"][:, None] > 0), inputs["x"], other)}


SPEC = KernelSpec(
    name="mask_one_condition_beside_a_loaded_mask_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "m_ptr": "*i32", "f_ptr": "*i32", "o_ptr": "*fp32", "s_ptr": "*fp32", "n": "i32",
               "R": "constexpr", "C": "constexpr", "OTHER": "constexpr"},
    constexprs={"R": R, "C": C, "OTHER": OTHER}, extra={"scalar_values": {"n": N}},
    args=[Arg("x", IN, "float32", (PROGRAMS * R, C)), Arg("m", IN, "int32", (PROGRAMS * R, C)),
          Arg("f", IN, "int32", (PROGRAMS * R,)), Arg("o", OUT, "float32", (PROGRAMS * R, C)),
          Arg("s", OUT, "float32", (PROGRAMS * R, C))],
    grid=(PROGRAMS,), reference=reference, make_inputs=make_inputs,
)
