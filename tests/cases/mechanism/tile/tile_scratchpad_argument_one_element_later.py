"""A zero, then the 512 elements of x, in the scratchpad (Arg.memory): the offsets of groups from their ends. The block
of 1,024 starts at the element before x's first, so its lane 1 takes what lane 0 of the slot holds. Breaks if the
elements are copied where they are, each into its own lane, or if the store leaves the slot."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

N, B = 512, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_one_element_later(x_ptr, y_ptr, N: tl.constexpr, B: tl.constexpr):
        at = tl.arange(0, B)
        inside = at < N + 1
        x = tl.load(x_ptr + at - 1, mask=(at >= 1) & inside, other=0)
        tl.store(y_ptr + at, tl.where(at < 1, 0, x), mask=inside)

    return tile_scratchpad_argument_one_element_later


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(1, 1 << 20, (N,), generator=g, dtype=torch.int32),
            "y": torch.full((N + 1,), -1, dtype=torch.int32)}


def reference(inputs):
    import torch
    return {"y": torch.cat([torch.zeros(1, dtype=torch.int32), inputs["x"]])}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_one_element_later", kernel=kernel,
    signature={"x_ptr": "*i32", "y_ptr": "*i32", "N": "constexpr", "B": "constexpr"}, constexprs={"N": N, "B": B},
    args=[Arg("x", IN, "int32", (N,), SCRATCHPAD), Arg("y", INOUT, "int32", (N + 1,), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
