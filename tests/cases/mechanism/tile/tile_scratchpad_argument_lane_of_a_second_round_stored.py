"""Column 130 of 128 rows of 256 elements, lane 2 of each row's second lane round, stored by a tile of 32 by 4. Breaks
if the column is stored in the first round, or if the slot's other lanes are written."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_lane_of_a_second_round_stored(x_ptr, y_ptr):
        y, x = tl.arange(0, 32)[:, None], tl.arange(0, 4)[None, :]
        v = tl.load(x_ptr + (x + 4 * y))
        tl.store(y_ptr + (130 + 256 * x + 1024 * y), v)

    return tile_scratchpad_argument_lane_of_a_second_round_stored


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(128, generator=g), "y": torch.randn(32768, generator=g)}


def reference(inputs):
    y = inputs["y"].clone()
    y[130::256] = inputs["x"]
    return {"y": y}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_lane_of_a_second_round_stored", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32"}, constexprs={},
    args=[Arg("x", IN, "float32", (128,)),
          Arg("y", INOUT, "float32", (32768,), SCRATCHPAD,
              sizes=(128, 256), strides=(256, 1), assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
