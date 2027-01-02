"""4 rows of 256 in the scratchpad joined after the columns of another tensor, whose number the launch gives: nothing
says how far before the tensor a program starts its load. Breaks if such a start is taken to lie in the tensor."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec
from pytorchsim_triton_compiler.contract.stop import Reason, Stop

R, C, W, B = 4, 256, 160, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_joined_at_a_run_time_column(x_ptr, y_ptr, o_ptr, w, R: tl.constexpr, C: tl.constexpr, B: tl.constexpr):
        c = (tl.program_id(0) * B + tl.arange(0, B))[None, :]
        r = tl.arange(0, R)[:, None]
        x = tl.load(x_ptr + r * w + c, mask=c < w, other=0.0)
        y = tl.load(y_ptr + r * C + c - w, mask=(c >= w) & (c < w + C), other=0.0)
        tl.store(o_ptr + r * (w + C) + c, tl.where(c < w, x, y), mask=c < w + C)

    return tile_scratchpad_argument_joined_at_a_run_time_column


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R * W, generator=g), "y": torch.randn(R * C, generator=g)}


def reference(inputs):
    import torch
    return {"o": torch.cat([inputs["x"].view(R, W), inputs["y"].view(R, C)], 1).reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_joined_at_a_run_time_column", kernel=kernel,
    signature={**dict.fromkeys(("x_ptr", "y_ptr", "o_ptr"), "*fp32"), "w": "i32",
               **dict.fromkeys(("R", "C", "B"), "constexpr")},
    constexprs={"R": R, "C": C, "B": B},
    args=[Arg("x", IN, "float32", (R, W)), Arg("y", IN, "float32", (R, C), SCRATCHPAD),
          Arg("o", OUT, "float32", (R, W + C))],
    grid=((W + C + B - 1) // B,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect="refuse", expect_stop=Stop("target-independent", Reason.SCRATCHPAD_ARGUMENT),
    expect_why="a load that may start before the tensor, by a number of elements the launch gives",
    extra={"scalar_args": [("w", "int32_t")], "scalar_values": {"w": W}},
)
