"""64 columns of x put into y, in the scratchpad (Arg.memory), from column 96 on, 8 rows a program: the tile starts in
lane 96 of the slot and goes on in the next lane round. Breaks if a store writes the lanes of a round its tile does not
reach, or the rows its mask leaves out."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

R, C, N, AT, B = 14, 256, 64, 96, 8


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_stored_off_lane_0(
            x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, N: tl.constexpr, AT: tl.constexpr, B: tl.constexpr):
        r, c = tl.program_id(0) * B + tl.arange(0, B)[:, None], tl.arange(0, N)[None, :]
        x = tl.load(x_ptr + r * N + c, mask=r < R, other=0.0)
        tl.store(y_ptr + r * C + AT + c, x, mask=r < R)

    return tile_scratchpad_argument_stored_off_lane_0


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((R, N), generator=g), "y": torch.randn((R, C), generator=g)}


def reference(inputs):
    y = inputs["y"].clone()
    y[:, AT:AT + N] = inputs["x"]
    return {"y": y}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_stored_off_lane_0", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr", "N": "constexpr",
               "AT": "constexpr", "B": "constexpr"},
    constexprs={"R": R, "C": C, "N": N, "AT": AT, "B": B},
    args=[Arg("x", IN, "float32", (R, N)), Arg("y", INOUT, "float32", (R, C), SCRATCHPAD)],
    grid=(2,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
