"""8192 rows of 2048 taken at once from a table in the scratchpad (Arg.memory): more than a lane holds, which the
refusal says, as the caller then takes smaller blocks. Breaks if it is refused as an access the compiler does not
know."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec
from pytorchsim_triton_compiler.contract.stop import Reason, Stop

N, R, C = 1024, 8192, 2048


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_gathered_over_budget(i_ptr, x_ptr, y_ptr, N: tl.constexpr, R: tl.constexpr,
                                                          C: tl.constexpr):
        row, column = tl.arange(0, R)[:, None], tl.arange(0, C)[None, :]
        i = tl.load(i_ptr + row)
        x = tl.load(x_ptr + tl.where(i < 0, i + N, i) * C + column)
        tl.store(y_ptr + row * C + column, x + 1)

    return tile_scratchpad_argument_rows_gathered_over_budget


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"i": torch.randint(-N, N, (R,), generator=g), "x": torch.randn(N, C, generator=g), "y": torch.zeros(R, C)}


def reference(inputs):
    import torch
    return {"y": inputs["x"][inputs["i"]] + 1}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_gathered_over_budget", kernel=kernel,
    signature={"i_ptr": "*i64", "x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr", "R": "constexpr",
               "C": "constexpr"},
    constexprs={"N": N, "R": R, "C": C},
    args=[Arg("i", IN, "int64", (R,)), Arg("x", IN, "float32", (N, C), SCRATCHPAD), Arg("y", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect="refuse", expect_stop=Stop("target-independent", Reason.SPAD_OVERFLOW),
    expect_why="the gathered rows take 512 KB of a lane, over the 128 KB one kernel may",
)
