"""A flag of each row, compared as a column and then given a third axis. Breaks it: the compare along one axis leaves no
extents, and the axis is added to none."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, C, K, OTHER = 32, 16, 4, 7.0


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_row_flag_given_a_third_axis_kernel(x_ptr, f_ptr, o_ptr, R: tl.constexpr, C: tl.constexpr, K: tl.constexpr,
                                                OTHER: tl.constexpr):
        row = tl.arange(0, R)
        at = (row[:, None, None] * C + tl.arange(0, C)[None, :, None]) * K + tl.arange(0, K)[None, None, :]
        flag = tl.load(f_ptr + row)[:, None]
        tl.store(o_ptr + at, tl.load(x_ptr + at, mask=(flag > 0)[:, :, None], other=OTHER))

    return mask_row_flag_given_a_third_axis_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((R, C, K), generator=g), "f": torch.randint(0, 2, (R,), generator=g, dtype=torch.int32)}


def reference(inputs):
    import torch
    return {"o": torch.where(inputs["f"][:, None, None] > 0, inputs["x"], torch.full_like(inputs["x"], OTHER))}


SPEC = KernelSpec(
    name="mask_row_flag_given_a_third_axis_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "f_ptr": "*i32", "o_ptr": "*fp32", "R": "constexpr", "C": "constexpr",
               "K": "constexpr", "OTHER": "constexpr"},
    constexprs={"R": R, "C": C, "K": K, "OTHER": OTHER},
    args=[Arg("x", IN, "float32", (R, C, K)), Arg("f", IN, "int32", (R,)), Arg("o", OUT, "float32", (R, C, K))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
