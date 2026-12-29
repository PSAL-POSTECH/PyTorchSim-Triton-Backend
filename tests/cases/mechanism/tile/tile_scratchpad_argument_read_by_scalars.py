"""y = x + n[at[p]] of program p, n of 300 and at of 3 elements in the scratchpad, whose elements the scalar instructions
read: at's one of each program, n's one in each lane round. Breaks if the launch's prologue does not fill the scalar
instructions' copies, or a longer array's lane rounds reach its copy out of order."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

P, M, AT = 3, 256, (138, 7, 269)


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_read_by_scalars(x_ptr, n_ptr, at_ptr, y_ptr, M: tl.constexpr):
        p = tl.program_id(0)
        i = p * M + tl.arange(0, M)
        tl.store(y_ptr + i, tl.load(x_ptr + i) + tl.load(n_ptr + tl.load(at_ptr + p)))

    return tile_scratchpad_argument_read_by_scalars


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-999, 999, (P, M), generator=g, dtype=torch.int32),
            "n": torch.randint(-999, 999, (300,), generator=g, dtype=torch.int32), "at": torch.tensor(AT, dtype=torch.int32)}


def reference(inputs):
    return {"y": inputs["x"] + inputs["n"][inputs["at"].long()][:, None]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_read_by_scalars", kernel=kernel,
    signature={"x_ptr": "*i32", "n_ptr": "*i32", "at_ptr": "*i32", "y_ptr": "*i32", "M": "constexpr"},
    constexprs={"M": M},
    args=[Arg("x", IN, "int32", (P, M)), Arg("n", IN, "int32", (300,), SCRATCHPAD), Arg("at", IN, "int32", (P,), SCRATCHPAD),
          Arg("y", OUT, "int32", (P, M))],
    grid=(P,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
