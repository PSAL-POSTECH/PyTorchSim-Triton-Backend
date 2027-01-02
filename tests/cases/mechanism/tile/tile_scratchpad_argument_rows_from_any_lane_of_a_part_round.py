"""16 rows of 1000 numbers in the scratchpad (Arg.memory), 250 a program, read 256 columns at a time and shifted by up
to two columns: a tile starts at any second lane, the first program's before the tensor, and a row's last lane round is
not full. Breaks if an element is taken from another lane, round or row, or from before or past the program's."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, BC, STEP, SHIFTS = 16, 1000, 256, 250, 3


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_from_any_lane_of_a_part_round(
            x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, BC: tl.constexpr, STEP: tl.constexpr,
            SHIFTS: tl.constexpr):
        c = tl.arange(0, BC)[None, :]
        row = tl.arange(0, R)[:, None] * C + tl.program_id(0) * STEP
        out = tl.zeros((R, BC), dtype=tl.float32)
        for shift in tl.static_range(SHIFTS):
            at = c + 2 * shift - 2
            out = out * 2 + tl.load(x_ptr + row + at, mask=(at >= 0) & (at < STEP), other=0.0)
        tl.store(y_ptr + row + c, out, mask=c < STEP)

    return tile_scratchpad_argument_rows_from_any_lane_of_a_part_round


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-8, 9, (R, C), generator=g).float()}


def reference(inputs):
    import torch
    x = torch.nn.functional.pad(inputs["x"].reshape(R, C // STEP, STEP), (2, 2))
    return {"y": sum(x[..., 2 * s:2 * s + STEP] * 2 ** (SHIFTS - 1 - s) for s in range(SHIFTS)).reshape(R, C)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_from_any_lane_of_a_part_round", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32",
               **{k: "constexpr" for k in ("R", "C", "BC", "STEP", "SHIFTS")}},
    constexprs={"R": R, "C": C, "BC": BC, "STEP": STEP, "SHIFTS": SHIFTS},
    args=[Arg("x", IN, "float32", (R, C), SCRATCHPAD), Arg("y", OUT, "float32", (R, C))],
    grid=(C // STEP,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
