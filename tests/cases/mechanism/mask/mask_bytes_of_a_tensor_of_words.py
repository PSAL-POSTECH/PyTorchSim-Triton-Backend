"""The 1,024 bytes of 256 int32 elements, each masked by a loaded one, read through a pointer cast to int8. Breaks it:
the tensor's 256 elements, counted in its own type, taken for 256 of the pointer's, so the tile ends after a quarter."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

WORDS, BLOCK, OTHER = 256, 1024, 7


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_bytes_of_a_tensor_of_words_kernel(x_ptr, m_ptr, o_ptr, BLOCK: tl.constexpr, OTHER: tl.constexpr):
        i = tl.arange(0, BLOCK)
        keep = tl.load(m_ptr + i) > 0
        tl.store(o_ptr + i, tl.load(tl.cast(x_ptr, tl.pointer_type(tl.int8)) + i, mask=keep, other=OTHER))

    return mask_bytes_of_a_tensor_of_words_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-2 ** 31, 2 ** 31, (WORDS,), generator=g).int(),
            "m": torch.randint(0, 2, (BLOCK,), generator=g).int()}


def reference(inputs):
    import torch
    return {"o": torch.where(inputs["m"] > 0, inputs["x"].view(torch.int8), torch.tensor(OTHER, dtype=torch.int8))}


SPEC = KernelSpec(
    name="mask_bytes_of_a_tensor_of_words_kernel", kernel=kernel,
    signature={"x_ptr": "*i32", "m_ptr": "*i32", "o_ptr": "*i8", "BLOCK": "constexpr", "OTHER": "constexpr"},
    constexprs={"BLOCK": BLOCK, "OTHER": OTHER},
    args=[Arg("x", IN, "int32", (WORDS,)), Arg("m", IN, "int32", (BLOCK,)), Arg("o", OUT, "int8", (BLOCK,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
