"""A load masked by the low bits of its index, `(i & 15) < n`. Breaks it: an integer `and` read as the `and` of two
masks takes the 15 for a condition."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

BLOCK, N, OTHER = 128, 5, 7.0


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_integer_and_is_no_range_kernel(x_ptr, o_ptr, n, BLOCK: tl.constexpr, OTHER: tl.constexpr):
        i = tl.arange(0, BLOCK)
        tl.store(o_ptr + i, tl.load(x_ptr + i, mask=(i & 15) < n, other=OTHER))

    return mask_integer_and_is_no_range_kernel


def make_inputs(torch, seed=0):
    return {"x": torch.randn((BLOCK,), generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    import torch
    return {"o": torch.where((torch.arange(BLOCK) & 15) < N, inputs["x"], torch.full((BLOCK,), OTHER))}


SPEC = KernelSpec(
    name="mask_integer_and_is_no_range_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "n": "i32", "BLOCK": "constexpr", "OTHER": "constexpr"},
    constexprs={"BLOCK": BLOCK, "OTHER": OTHER}, extra={"scalar_values": {"n": N}},
    args=[Arg("x", IN, "float32", (BLOCK,)), Arg("o", OUT, "float32", (BLOCK,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
