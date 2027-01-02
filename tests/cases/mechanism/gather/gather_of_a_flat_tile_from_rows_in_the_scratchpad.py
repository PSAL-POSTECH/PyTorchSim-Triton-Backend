"""A row of 8192 held in the scratchpad as [1024, 8], read whole as a [128, 64] tile whose lanes swap in pairs. Breaks
if the gather takes its source on the slot's lanes, where a dim of the tile is split between lanes and registers."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, L, D = 1024, 8, 128, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def gather_of_a_flat_tile_from_rows_in_the_scratchpad(x_ptr, y_ptr, L: tl.constexpr, D: tl.constexpr):
        lane = tl.arange(0, L)[:, None]
        at = tl.arange(0, D)[None, :] * L + lane
        x = tl.load(x_ptr + at) + 1
        tl.store(y_ptr + at, tl.gather(x, tl.broadcast_to(lane ^ 1, (L, D)), 0))

    return gather_of_a_flat_tile_from_rows_in_the_scratchpad


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-99, 99, (R, C), generator=g, dtype=torch.int32),
            "y": torch.zeros(D * L, dtype=torch.int32)}


def reference(inputs):
    x = inputs["x"].reshape(-1, 2) + 1
    return {"y": x.flip(1).reshape(-1)}


SPEC = KernelSpec(
    name="gather_of_a_flat_tile_from_rows_in_the_scratchpad", kernel=kernel,
    signature={"x_ptr": "*i32", "y_ptr": "*i32", "L": "constexpr", "D": "constexpr"},
    constexprs={"L": L, "D": D},
    args=[Arg("x", IN, "int32", (R, C), SCRATCHPAD), Arg("y", OUT, "int32", (D * L,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
