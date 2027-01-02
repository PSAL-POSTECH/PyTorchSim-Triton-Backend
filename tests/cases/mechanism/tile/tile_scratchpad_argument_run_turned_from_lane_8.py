"""x, a row of 24 in the scratchpad (Arg.memory), is read from its element 8 on as a 4 x 4 tile, both of whose axes run
over the slot's lanes: 16 lanes from lane 8, which are no equal part of the row. Breaks if the tile is refused, or
read from lane 0."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_run_turned_from_lane_8(x_ptr, y_ptr, z_ptr, N: tl.constexpr):
        r, c = tl.arange(0, N)[:, None], tl.arange(0, N)[None, :]
        x = tl.load(x_ptr + 8 + r * N + c) * 2.0
        tl.store(y_ptr + r * N + c, x)
        tl.store(z_ptr + tl.arange(0, N), tl.max(x, 1))

    return tile_scratchpad_argument_run_turned_from_lane_8


def make_inputs(torch, seed=0):
    return {"x": torch.randn(1, 24, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    y = inputs["x"].reshape(24)[8:].reshape(4, 4) * 2.0
    return {"y": y, "z": y.amax(1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_run_turned_from_lane_8", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "z_ptr": "*fp32", "N": "constexpr"}, constexprs={"N": 4},
    args=[Arg("x", IN, "float32", (1, 24), SCRATCHPAD), Arg("y", OUT, "float32", (4, 4)),
          Arg("z", OUT, "float32", (4,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
