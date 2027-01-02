"""90 rows of one element in the scratchpad, 96 with padding, stored from a computed tile of 128. Breaks if the slot
is seen past its rows where a tile padded to the lanes is stored."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, B, W = 90, 128, 8


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim as pytorchsim_extra

    @triton.jit
    def tile_scratchpad_argument_of_one_column_shorter_than_its_tile(x_ptr, y_ptr, N: tl.constexpr, B: tl.constexpr,
                                                                     W: tl.constexpr):
        r = tl.program_id(0) * B + tl.arange(0, B)[:, None]
        x = tl.load(x_ptr + r * W + tl.arange(0, W)[None, :], mask=r < N, other=0)
        x = pytorchsim_extra.layout_constraint(x, pytorchsim_extra.lane_layout((0, 1)))
        a, b = tl.split(tl.permute(tl.reshape(x, (B, 2, 4)), (0, 2, 1)))
        a, b = tl.split(tl.permute(tl.reshape(tl.maximum(a, b), (B, 2, 2)), (0, 2, 1)))
        a, b = tl.split(tl.permute(tl.reshape(tl.maximum(a, b), (B, 2, 1)), (0, 2, 1)))
        tl.store(y_ptr + r + tl.arange(0, 1)[None, :], tl.maximum(a, b), mask=r < N)

    return tile_scratchpad_argument_of_one_column_shorter_than_its_tile


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(0, 1 << 30, (N, W), generator=g, dtype=torch.int32)}


def reference(inputs):
    return {"y": inputs["x"].amax(1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_of_one_column_shorter_than_its_tile", kernel=kernel,
    signature={"x_ptr": "*i32", "y_ptr": "*i32", "N": "constexpr", "B": "constexpr", "W": "constexpr"},
    constexprs={"N": N, "B": B, "W": W},
    args=[Arg("x", IN, "int32", (N, W)),
          Arg("y", OUT, "int32", (N,), SCRATCHPAD, sizes=(N, 1), strides=(1, 1), assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
