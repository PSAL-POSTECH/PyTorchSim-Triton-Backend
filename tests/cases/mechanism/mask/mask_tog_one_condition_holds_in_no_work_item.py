"""A load whose mask is one condition for every element, `pid < n` with n = 0: no work item moves anything. Breaks if
togcheck cannot evaluate a size that a compare selects, and takes that transfer for one the TOG lost."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

C, PROGRAMS, N, OTHER = 64, 2, 0, 2.0


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_tog_one_condition_holds_in_no_work_item(x_ptr, o_ptr, n, C: tl.constexpr, OTHER: tl.constexpr):
        pid = tl.program_id(0)
        at = pid * C + tl.arange(0, C)
        tl.store(o_ptr + at, tl.load(x_ptr + at, mask=pid < n, other=OTHER) + 1.0)

    return mask_tog_one_condition_holds_in_no_work_item


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(PROGRAMS * C, generator=g)}


def reference(inputs):
    import torch
    return {"o": torch.full_like(inputs["x"], OTHER + 1.0)}


SPEC = KernelSpec(
    name="mask_tog_one_condition_holds_in_no_work_item", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "n": "i32", "C": "constexpr", "OTHER": "constexpr"},
    constexprs={"C": C, "OTHER": OTHER}, extra={"scalar_values": {"n": N}},
    args=[Arg("x", IN, "float32", (PROGRAMS * C,)), Arg("o", OUT, "float32", (PROGRAMS * C,))],
    grid=(PROGRAMS,), reference=reference, make_inputs=make_inputs,
)
