"""Single elements of a row of 300 in the scratchpad (Arg.memory), three lane rounds, taken at 200 indices. Breaks if an
index names an element of its own lane round alone, or is refused for a table of another length than the indices."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, K, B = 300, 200, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_elements_gathered(i_ptr, x_ptr, y_ptr, K: tl.constexpr, B: tl.constexpr):
        at = tl.arange(0, B)
        i = tl.load(i_ptr + at, mask=at < K, other=0)
        tl.store(y_ptr + at, tl.load(x_ptr + i) + 1, mask=at < K)

    return tile_scratchpad_argument_elements_gathered


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"i": torch.randint(0, N, (K,), generator=g), "x": torch.randn(N, generator=g), "y": torch.zeros(K)}


def reference(inputs):
    return {"y": inputs["x"][inputs["i"]] + 1}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_elements_gathered", kernel=kernel,
    signature={"i_ptr": "*i64", "x_ptr": "*fp32", "y_ptr": "*fp32", "K": "constexpr", "B": "constexpr"},
    constexprs={"K": K, "B": B},
    args=[Arg("i", IN, "int64", (K,)), Arg("x", IN, "float32", (N,), SCRATCHPAD), Arg("y", OUT, "float32", (K,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
