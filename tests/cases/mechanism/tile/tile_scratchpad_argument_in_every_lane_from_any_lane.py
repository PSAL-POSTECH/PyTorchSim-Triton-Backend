"""A row of 2048 numbers in the scratchpad (Arg.memory) that scales the rows of a matrix, read by a tile of 512 rows
from row 1776, which the launch gives: lane 112 of the slot, and past its end. Breaks if a row takes another lane's
number."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, K, B, FIRST = 2048, 128, 512, 1776


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_in_every_lane_from_any_lane(x_ptr, s_ptr, y_ptr, step, M: tl.constexpr,
                                                             K: tl.constexpr, B: tl.constexpr):
        i, k = tl.arange(0, B)[:, None], tl.arange(0, K)[None, :]
        m = step * 8 + i
        x = tl.load(x_ptr + i * K + k)
        s = tl.load(s_ptr + m, mask=m < M, other=2.0)
        tl.store(y_ptr + i * K + k, x * s)

    return tile_scratchpad_argument_in_every_lane_from_any_lane


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(B, K, generator=g), "s": torch.randn(M, generator=g)}


def reference(inputs):
    import torch
    s = torch.cat((inputs["s"][FIRST:], torch.full((FIRST + B - M,), 2.0)))
    return {"y": inputs["x"] * s[:, None]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_in_every_lane_from_any_lane", kernel=kernel,
    signature={"x_ptr": "*fp32", "s_ptr": "*fp32", "y_ptr": "*fp32", "step": "i32", "M": "constexpr", "K": "constexpr",
               "B": "constexpr"},
    constexprs={"M": M, "K": K, "B": B},
    args=[Arg("x", IN, "float32", (B, K)), Arg("s", IN, "float32", (M,), SCRATCHPAD), Arg("y", OUT, "float32", (B, K))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    extra={"scalar_args": [("step", "int32_t")], "scalar_values": {"step": FIRST // 8}},
)
