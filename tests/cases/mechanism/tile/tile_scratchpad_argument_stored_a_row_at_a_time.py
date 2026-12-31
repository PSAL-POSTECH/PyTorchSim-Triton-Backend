"""x, 64 kernels of 3 x 7 x 7 taps in DRAM, copied a tap of every kernel at a time into the scratchpad (Arg.memory),
whose lanes hold the kernels. Breaks if the tile, 147 elements a step from an element the loop gives below 147, is
taken to start in any lane."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 64, 147


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_stored_a_row_at_a_time(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr):
        r = tl.arange(0, R)[None, :]
        for start in range(0, C):
            at = start + tl.arange(0, 1)[:, None] + r * C
            tl.store(y_ptr + at, tl.load(x_ptr + at))

    return tile_scratchpad_argument_stored_a_row_at_a_time


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R * C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_stored_a_row_at_a_time", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (R * C,)),
          Arg("y", OUT, "float32", (R * C,), SCRATCHPAD, sizes=(R, 3, 7, 7))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
