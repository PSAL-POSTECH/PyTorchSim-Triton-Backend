"""1024 rows of one element in the scratchpad, all in lane 0 as XLA lays s32[1024,1]{1,0}, 128 stored by each program
from a tile with its rows over the lanes. Breaks if a top-k cannot write its results where XLA has them."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, B = 1024, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_of_one_column_stored_by_programs(x_ptr, y_ptr, N: tl.constexpr, B: tl.constexpr):
        i = tl.program_id(0) * B + tl.arange(0, B)[:, None]
        c = tl.arange(0, 1)[None, :]
        tl.store(y_ptr + i + c, tl.load(x_ptr + i + c) ^ 65535)

    return tile_scratchpad_argument_of_one_column_stored_by_programs


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(0, 1 << 30, (N,), generator=g, dtype=torch.int32)}


def reference(inputs):
    return {"y": inputs["x"] ^ 65535}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_of_one_column_stored_by_programs", kernel=kernel,
    signature={"x_ptr": "*i32", "y_ptr": "*i32", "N": "constexpr", "B": "constexpr"},
    constexprs={"N": N, "B": B},
    args=[Arg("x", IN, "int32", (N,), SCRATCHPAD),
          Arg("y", OUT, "int32", (N,), SCRATCHPAD, sizes=(N, 1), strides=(1, 1), assigned=True)],
    grid=(N // B,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
