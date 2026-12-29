"""Rows gathered where their flag is set, from a low row on, and with a remainder and a bound of the columns. Breaks it:
the flag takes the extent of the box beside it and not its low, or stands for a remainder it does not say."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

ROWS, R, C, LOW, N, OTHER = 40, 32, 16, 3, 7, 7.0


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_gathered_rows_by_a_flag_and_a_low_kernel(x_ptr, i_ptr, f_ptr, o_ptr, s_ptr, n, R: tl.constexpr,
                                                      C: tl.constexpr, LOW: tl.constexpr, OTHER: tl.constexpr):
        row, col = tl.arange(0, R), tl.arange(0, C)[None, :]
        flag = tl.load(f_ptr + row) > 0
        src = x_ptr + tl.load(i_ptr + row)[:, None] * C + col
        at = row[:, None] * C + col
        tl.store(o_ptr + at, tl.load(src, mask=flag[:, None] & (row[:, None] >= LOW), other=OTHER))
        tl.store(s_ptr + at, tl.load(src, mask=flag[:, None] & (col % 4 < 2) & (col < n), other=OTHER))

    return mask_gathered_rows_by_a_flag_and_a_low_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((ROWS, C), generator=g), "i": torch.randperm(ROWS, generator=g)[:R].int(),
            "f": torch.randint(0, 2, (R,), generator=g, dtype=torch.int32)}


def reference(inputs):
    import torch
    x, flag = inputs["x"][inputs["i"].long()], inputs["f"][:, None] > 0
    row, col = torch.arange(R)[:, None], torch.arange(C)[None, :]
    other = torch.full_like(x, OTHER)
    return {"o": torch.where(flag & (row >= LOW), x, other),
            "s": torch.where(flag & (col % 4 < 2) & (col < N), x, other)}


SPEC = KernelSpec(
    name="mask_gathered_rows_by_a_flag_and_a_low_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "i_ptr": "*i32", "f_ptr": "*i32", "o_ptr": "*fp32", "s_ptr": "*fp32", "n": "i32",
               "R": "constexpr", "C": "constexpr", "LOW": "constexpr", "OTHER": "constexpr"},
    constexprs={"R": R, "C": C, "LOW": LOW, "OTHER": OTHER}, extra={"scalar_values": {"n": N}},
    args=[Arg("x", IN, "float32", (ROWS, C)), Arg("i", IN, "int32", (R,)), Arg("f", IN, "int32", (R,)),
          Arg("o", OUT, "float32", (R, C)), Arg("s", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
