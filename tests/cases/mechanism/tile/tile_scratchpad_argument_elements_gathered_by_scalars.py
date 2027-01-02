"""Single elements of a row of 300 in the scratchpad (Arg.memory), three lane rounds, taken at 200 indices there too,
which the scalar instructions read. Breaks if they are not in the copy the launch's prologue makes, or are read past
its end."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, K, B = 300, 200, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_elements_gathered_by_scalars(i_ptr, x_ptr, y_ptr, K: tl.constexpr, B: tl.constexpr):
        at = tl.arange(0, B)
        i = tl.load(i_ptr + at, mask=at < K, other=0)
        tl.store(y_ptr + at, tl.load(x_ptr + i) + 1, mask=at < K)

    return tile_scratchpad_argument_elements_gathered_by_scalars


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"i": torch.randint(0, N, (K,), generator=g, dtype=torch.int32), "x": torch.randn(N, generator=g),
            "y": torch.zeros(K)}


def reference(inputs):
    return {"y": inputs["x"][inputs["i"]] + 1}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_elements_gathered_by_scalars", kernel=kernel,
    signature={"i_ptr": "*i32", "x_ptr": "*fp32", "y_ptr": "*fp32", "K": "constexpr", "B": "constexpr"},
    constexprs={"K": K, "B": B},
    args=[Arg("i", IN, "int32", (K,), SCRATCHPAD), Arg("x", IN, "float32", (N,), SCRATCHPAD),
          Arg("y", OUT, "float32", (K,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 1, "pytorchsim.gather": 1}},
)
