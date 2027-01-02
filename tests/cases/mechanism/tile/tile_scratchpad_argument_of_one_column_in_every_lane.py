"""90 rows of one element in the scratchpad, 96 with their padding, read into every lane by a tile of 128 for a running
sum. Breaks if the rows the slot does not have are read."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, B = 90, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_of_one_column_in_every_lane(x_ptr, y_ptr, N: tl.constexpr, B: tl.constexpr):
        i = tl.arange(0, B)
        x = tl.load(x_ptr + i, mask=i < N, other=0).to(tl.float32)
        tl.store(y_ptr + i, tl.cumsum(x, 0), mask=i < N)

    return tile_scratchpad_argument_of_one_column_in_every_lane


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-99, 99, (N,), generator=g, dtype=torch.int32)}


def reference(inputs):
    return {"y": inputs["x"].float().cumsum(0)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_of_one_column_in_every_lane", kernel=kernel,
    signature={"x_ptr": "*i32", "y_ptr": "*fp32", "N": "constexpr", "B": "constexpr"},
    constexprs={"N": N, "B": B},
    args=[Arg("x", IN, "int32", (N,), SCRATCHPAD, sizes=(N, 1), strides=(1, 1), assigned=True),
          Arg("y", OUT, "float32", (N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
