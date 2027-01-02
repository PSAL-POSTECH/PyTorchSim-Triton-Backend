"""ResNet-50's 3x3 max pool with stride 2 of one image, [column, channel, line] with a line a lane: an output column's 3
columns are copied and widened, their maximum turned to a channel a lane, there the maximum of 3 lines taken and turned
back. Written by hand: an operation of the model as XLA compiles it, which PyTorchSim does not build yet."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def max_pool_of_lanes(y_ptr, narrow_ptr, wide_ptr, turned_ptr, out_ptr, LINES: tl.constexpr):
        """An output column a program. The first has no column before it and takes its own twice."""
        w, c, h = tl.program_id(0), tl.arange(0, 64)[:, None], tl.arange(0, 128)[None, :]
        for x in tl.static_range(0, 3):
            column = tl.load(y_ptr + ((2 * w + x - 1 + ((w == 0) & (x == 0))) * 64 + c) * 128 + h)
            tl.store(narrow_ptr + (x * 64 + c) * 128 + h, column)
        for x in tl.static_range(0, 3):
            tl.store(wide_ptr + (x * 64 + c) * 128 + h, tl.load(narrow_ptr + (x * 64 + c) * 128 + h).to(tl.float32))
        best = tl.load(wide_ptr + (64 + c) * 128 + h)
        best = tl.maximum(best, tl.load(wide_ptr + (128 + c) * 128 + h), tl.PropagateNan.ALL)
        best = tl.maximum(best, tl.load(wide_ptr + c * 128 + h), tl.PropagateNan.ALL)
        # The lines behind a line of zeros: nothing is below 0 after the relu.
        line, k, o = tl.arange(0, 128)[:, None], tl.arange(0, 64)[None, :], tl.arange(0, 64)[:, None]
        tl.store(turned_ptr + k, tl.zeros((1, 64), dtype=tl.float32))
        tl.store(turned_ptr + (1 + line) * 64 + k, layout_constraint(tl.trans(best), lane_layout([1, 0])),
                 mask=line < LINES + 1)
        most = tl.load(turned_ptr + 2 * o * 64 + k, mask=o < LINES // 2)
        most = tl.maximum(most, tl.load(turned_ptr + (2 * o + 1) * 64 + k, mask=o < LINES // 2), tl.PropagateNan.ALL)
        most = tl.maximum(most, tl.load(turned_ptr + (2 * o + 2) * 64 + k, mask=o < LINES // 2), tl.PropagateNan.ALL)
        most = layout_constraint(tl.trans(most), lane_layout([1, 0]))
        tl.store(out_ptr + (w * 64 + c) * 128 + k, most.to(tl.bfloat16), mask=k < LINES // 2)

    return max_pool_of_lanes


def make_inputs(torch, seed=0):
    y = torch.zeros(112, 64, 128)
    y[..., :112] = torch.randn(112, 64, 112, generator=torch.Generator().manual_seed(seed)).relu()
    return {"y": y.bfloat16(), "narrow": torch.zeros(192, 128, dtype=torch.bfloat16), "wide": torch.zeros(192, 128),
            "turned": torch.zeros(128, 64)}


def reference(inputs):
    import torch
    y = inputs["y"][..., :112].float().permute(1, 2, 0)[None]
    out = torch.zeros(56, 64, 128, dtype=torch.bfloat16)
    out[..., :56] = torch.nn.functional.max_pool2d(y, 3, 2, 1)[0].permute(2, 0, 1)
    return {"out": out}


SPEC = KernelSpec(
    name="max_pool_of_lanes", kernel=kernel,
    signature={"y_ptr": "*bf16", "narrow_ptr": "*bf16", "wide_ptr": "*fp32", "turned_ptr": "*fp32", "out_ptr": "*bf16",
               "LINES": "constexpr"},
    constexprs={"LINES": 112},
    args=[Arg("y", IN, "bfloat16", (112, 64, 128), SCRATCHPAD, assigned=True),
          Arg("narrow", IN, "bfloat16", (192, 128), SCRATCHPAD, assigned=True),
          Arg("wide", IN, "float32", (192, 128), SCRATCHPAD, assigned=True),
          Arg("turned", IN, "float32", (128, 64), SCRATCHPAD, assigned=True),
          Arg("out", OUT, "bfloat16", (56, 64, 128), SCRATCHPAD, assigned=True)],
    grid=(56, 1, 1), parallel_axes=("z", "y", "x"), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
