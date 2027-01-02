"""1024 rows of one element in the scratchpad, all in lane 0 as XLA lays s32[1024,1]{1,0}, loaded and stored as a
row over the lanes. Breaks if the slot of a top-k's result is refused to a loop that walks it flat."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, B = 1024, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_of_one_column_walked_flat(x_ptr, y_ptr, N: tl.constexpr, B: tl.constexpr):
        i = tl.arange(0, B)
        tl.store(y_ptr + i, tl.load(x_ptr + i) ^ 65535)

    return tile_scratchpad_argument_of_one_column_walked_flat


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(0, 1 << 30, (N,), generator=g, dtype=torch.int32)}


def reference(inputs):
    return {"y": inputs["x"] ^ 65535}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_of_one_column_walked_flat", kernel=kernel,
    signature={"x_ptr": "*i32", "y_ptr": "*i32", "N": "constexpr", "B": "constexpr"},
    constexprs={"N": N, "B": B},
    args=[Arg("x", IN, "int32", (N,), SCRATCHPAD, sizes=(N, 1), strides=(1, 1), assigned=True),
          Arg("y", OUT, "int32", (N,), SCRATCHPAD, sizes=(N, 1), strides=(1, 1), assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
