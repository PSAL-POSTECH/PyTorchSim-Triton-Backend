"""8 images of ResNet-50, [image, colour, line, column] in DRAM with a column a lane, brought to the scratchpad with an
image a lane, [line, column, colour, image]: 8 lines a program, 128 columns at a time, turned a line and a colour at a
time. Written by hand: an operation of the model as XLA compiles it, which PyTorchSim does not build yet."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

LINES, COLUMNS, BLOCK_H = 224, 224, 8


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def images_to_lanes(IMAGE, X, LINES: tl.constexpr, COLUMNS: tl.constexpr, BLOCK_H: tl.constexpr):
        h = (tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H))[:, None, None, None]
        w = tl.arange(0, 128)[None, None, None, :]
        c = tl.arange(0, 4)[None, :, None, None]
        n = tl.arange(0, 8)[None, None, :, None]
        for first in tl.static_range(0, COLUMNS, 128):
            x = tl.load(IMAGE + ((n * 3 + c) * LINES + h) * COLUMNS + first + w, mask=(c < 3) & (w < COLUMNS - first))
            x = layout_constraint(x, lane_layout([3, 2, 1, 0]))
            tl.store(X + (h * COLUMNS + first + w) * 32 + c * 8 + n, x, mask=w < COLUMNS - first)

    return images_to_lanes


def make_inputs(torch, seed=0):
    return {"IMAGE": torch.randn(8, 3, LINES, COLUMNS, generator=torch.Generator().manual_seed(seed)).bfloat16()}


def reference(inputs):
    import torch
    out = torch.zeros(LINES, COLUMNS, 4, 8, dtype=torch.bfloat16)
    out[:, :, :3] = inputs["IMAGE"].permute(2, 3, 1, 0)
    return {"X": out}


SPEC = KernelSpec(
    name="images_to_lanes", kernel=kernel,
    signature={"IMAGE": "*bf16", "X": "*bf16", **{k: "constexpr" for k in ("LINES", "COLUMNS", "BLOCK_H")}},
    constexprs={"LINES": LINES, "COLUMNS": COLUMNS, "BLOCK_H": BLOCK_H},
    args=[Arg("IMAGE", IN, "bfloat16", (8, 3, LINES, COLUMNS)),
          Arg("X", OUT, "bfloat16", (LINES, COLUMNS, 4, 8), SCRATCHPAD, assigned=True)],
    grid=(LINES // BLOCK_H, 1, 1), parallel_axes=("z", "y", "x"), reference=reference, make_inputs=make_inputs,
    rtol=0.0, atol=0.0,
)
