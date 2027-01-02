"""The elements of a vector in the scratchpad (Arg.memory) taken in the order an index gives, and the order's inverse
written there. Breaks if an access at an index per element is refused, or an element is taken from another lane."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, OUT, SCRATCHPAD, Arg, KernelSpec

N = 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_elements_permuted(i_ptr, x_ptr, y_ptr, o_ptr, N: tl.constexpr):
        at = tl.arange(0, N)
        order = tl.load(i_ptr + at)
        tl.store(y_ptr + at, tl.load(x_ptr + order))
        tl.store(o_ptr + order, at.to(tl.int64))

    return tile_scratchpad_argument_elements_permuted


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"i": torch.randperm(N, generator=g), "x": torch.randn(N, generator=g), "y": torch.zeros(N),
            "o": torch.zeros(N, dtype=torch.int64)}


def reference(inputs):
    import torch
    return {"y": inputs["x"][inputs["i"]], "o": torch.argsort(inputs["i"])}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_elements_permuted", kernel=kernel,
    signature={"i_ptr": "*i64", "x_ptr": "*fp32", "y_ptr": "*fp32", "o_ptr": "*i64", "N": "constexpr"},
    constexprs={"N": N},
    args=[Arg("i", IN, "int64", (N,)), Arg("x", IN, "float32", (N,), SCRATCHPAD), Arg("y", OUT, "float32", (N,)),
          Arg("o", INOUT, "int64", (N,), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
