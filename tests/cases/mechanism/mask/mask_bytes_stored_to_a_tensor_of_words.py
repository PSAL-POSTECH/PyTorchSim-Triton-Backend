"""1,024 bytes, each masked by a loaded one, stored to 256 int32 elements through a pointer cast to int8. Breaks it: the
tensor's 256 elements, counted in its own type, taken for 256 of the pointer's: the store is refused as one past it."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, INOUT

WORDS, BLOCK = 256, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_bytes_stored_to_a_tensor_of_words_kernel(x_ptr, m_ptr, o_ptr, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        tl.store(tl.cast(o_ptr, tl.pointer_type(tl.int8)) + i, tl.load(x_ptr + i), mask=tl.load(m_ptr + i) > 0)

    return mask_bytes_stored_to_a_tensor_of_words_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-128, 128, (BLOCK,), generator=g).to(torch.int8),
            "m": torch.randint(0, 2, (BLOCK,), generator=g).int(),
            "o": torch.randint(-2 ** 31, 2 ** 31, (WORDS,), generator=g).int()}


def reference(inputs):
    import torch
    held = inputs["o"].view(torch.int8)
    return {"o": torch.where(inputs["m"] > 0, inputs["x"], held).view(torch.int32)}


SPEC = KernelSpec(
    name="mask_bytes_stored_to_a_tensor_of_words_kernel", kernel=kernel,
    signature={"x_ptr": "*i8", "m_ptr": "*i32", "o_ptr": "*i32", "BLOCK": "constexpr"},
    constexprs={"BLOCK": BLOCK},
    args=[Arg("x", IN, "int8", (BLOCK,)), Arg("m", IN, "int32", (BLOCK,)), Arg("o", INOUT, "int32", (WORDS,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
