"""A load and a store whose mask is one condition for every element. Breaks it: a mask read only as extents is the whole
tile, so the program whose condition is false reads the tile, or writes it."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, INOUT, OUT

R, C, PROGRAMS, N, OTHER = 128, 16, 2, 1, 7.0


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_one_condition_for_every_element_kernel(x_ptr, o_ptr, s_ptr, n, R: tl.constexpr, C: tl.constexpr,
                                                    OTHER: tl.constexpr):
        pid = tl.program_id(0)
        at = (pid * R + tl.arange(0, R))[:, None] * C + tl.arange(0, C)[None, :]
        x = tl.load(x_ptr + at, mask=pid < n, other=OTHER)
        tl.store(o_ptr + at, x + 1.0)
        tl.store(s_ptr + at, x * 2.0, mask=pid >= n)

    return mask_one_condition_for_every_element_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((PROGRAMS * R, C), generator=g), "s": torch.full((PROGRAMS * R, C), 3.0)}


def reference(inputs):
    x, s = inputs["x"].clone(), inputs["s"].clone()
    x[N * R:] = OTHER
    s[N * R:] = x[N * R:] * 2.0
    return {"o": x + 1.0, "s": s}


SPEC = KernelSpec(
    name="mask_one_condition_for_every_element_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "s_ptr": "*fp32", "n": "i32", "R": "constexpr", "C": "constexpr",
               "OTHER": "constexpr"},
    constexprs={"R": R, "C": C, "OTHER": OTHER}, extra={"scalar_values": {"n": N}},
    args=[Arg("x", IN, "float32", (PROGRAMS * R, C)), Arg("o", OUT, "float32", (PROGRAMS * R, C)),
          Arg("s", INOUT, "float32", (PROGRAMS * R, C))],
    grid=(PROGRAMS,), reference=reference, make_inputs=make_inputs,
)
