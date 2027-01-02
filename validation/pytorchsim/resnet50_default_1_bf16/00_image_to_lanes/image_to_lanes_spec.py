"""An image of ResNet-50, [colour, line, column] in DRAM with a column a lane, brought to the scratchpad with a line a
lane, [colour, half of the lines, column, line], 3 columns of zeros before its 224 and 29 behind. Written by hand: an
operation of the model as XLA compiles it, which PyTorchSim does not build yet."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def image_to_lanes(image_ptr, out_ptr, COLUMNS: tl.constexpr):
        LANES: tl.constexpr = lane_layout([2, 1, 0])
        colour, half = tl.arange(0, 4)[:, None, None], tl.arange(0, 8)[:, None, None]
        h, w = tl.arange(0, 128)[None, :, None], tl.arange(0, 256)[None, None, :]
        line, column = tl.arange(0, 128)[None, None, :], tl.arange(0, 256)[None, :, None]
        edge = tl.arange(0, 32)[None, :, None]
        for behind in tl.static_range(0, 2):
            tl.store(out_ptr + (half * 256 + (3 + COLUMNS) * behind + edge) * 128 + line,
                     tl.zeros((8, 32, 128), dtype=tl.bfloat16), mask=edge < 3 + 26 * behind)
        first = tl.load(image_ptr + (colour * 224 + h) * 256 + w, mask=colour < 3)
        second = tl.load(image_ptr + (colour * 224 + 128 + h) * 256 + w, mask=(colour < 3) & (h < 96))
        first = layout_constraint(layout_constraint(first, LANES).permute(0, 2, 1), LANES)
        tl.store(out_ptr + (colour * 512 + 3 + column) * 128 + line, first, mask=(colour < 3) & (column < COLUMNS))
        second = layout_constraint(layout_constraint(second, LANES).permute(0, 2, 1), LANES)
        tl.store(out_ptr + (colour * 512 + 256 + 3 + column) * 128 + line, second,
                 mask=(colour < 3) & (line < 96) & (column < COLUMNS))

    return image_to_lanes


def make_inputs(torch, seed=0):
    image = torch.randn(3, 224, 224, generator=torch.Generator().manual_seed(seed))
    return {"image": torch.nn.functional.pad(image, (0, 32)).bfloat16()}


def reference(inputs):
    import torch
    image, out = inputs["image"][:, :, :224].transpose(1, 2), torch.zeros(4, 2, 256, 128, dtype=torch.bfloat16)
    out[:3, 0, 3:227], out[:3, 1, 3:227, :96] = image[..., :128], image[..., 128:]
    return {"out": out}


SPEC = KernelSpec(
    name="image_to_lanes", kernel=kernel,
    signature={"image_ptr": "*bf16", "out_ptr": "*bf16", "COLUMNS": "constexpr"}, constexprs={"COLUMNS": 224},
    args=[Arg("image", IN, "bfloat16", (3, 224, 256)),
          Arg("out", OUT, "bfloat16", (4, 2, 256, 128), SCRATCHPAD, assigned=True)],
    grid=(1, 1, 1), parallel_axes=("z", "y", "x"), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
