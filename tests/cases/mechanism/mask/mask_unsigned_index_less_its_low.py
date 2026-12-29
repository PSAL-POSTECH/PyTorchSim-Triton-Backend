"""Elements kept by one unsigned compare, `(i - 3) < 29` of a uint32 index: false for the first three, whose difference
is far above 29. Breaks it: the compare folded to true because no difference reaches 29 as a signed number."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

BLOCK, LOW, OTHER = 32, 3, 7.0


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_unsigned_index_less_its_low_kernel(x_ptr, o_ptr, BLOCK: tl.constexpr, LOW: tl.constexpr,
                                                OTHER: tl.constexpr):
        i = tl.arange(0, BLOCK)
        x = tl.load(x_ptr + i)
        tl.store(o_ptr + i, tl.where((i - LOW).to(tl.uint32) < BLOCK - LOW, x, OTHER))

    return mask_unsigned_index_less_its_low_kernel


def make_inputs(torch, seed=0):
    return {"x": torch.randn((BLOCK,), generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    o = inputs["x"].clone()
    o[:LOW] = OTHER
    return {"o": o}


SPEC = KernelSpec(
    name="mask_unsigned_index_less_its_low_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "BLOCK": "constexpr", "LOW": "constexpr", "OTHER": "constexpr"},
    constexprs={"BLOCK": BLOCK, "LOW": LOW, "OTHER": OTHER},
    args=[Arg("x", IN, "float32", (BLOCK,)), Arg("o", OUT, "float32", (BLOCK,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
