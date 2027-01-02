"""The last 192 columns of two rows of 256, read from a slot of one row of 512 into a slot of two rows of 192, as
Qwen3-Next's decode splits a value off its gate. Breaks if a vector over the two rows is taken to step lane rounds at
the slot's second, half full one."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, FROM, OF = 2, 256, 64, 192


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_two_rows_of_a_lane_round_and_a_half(
            x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr, FROM: tl.constexpr, OF: tl.constexpr):
        row = tl.arange(0, R)[:, None]
        column = tl.arange(0, C)[None, :]
        x = tl.load(x_ptr + row * C + column + FROM, mask=column < OF)
        tl.store(y_ptr + row * OF + column, x, mask=column < OF)

    return tile_scratchpad_argument_two_rows_of_a_lane_round_and_a_half


def make_inputs(torch, seed=0):
    return {"x": torch.randn(1, R * C, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)}


def reference(inputs):
    return {"y": inputs["x"].reshape(R, C)[:, FROM:]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_two_rows_of_a_lane_round_and_a_half", kernel=kernel,
    signature={"x_ptr": "*bf16", "y_ptr": "*bf16", **{k: "constexpr" for k in ("R", "C", "FROM", "OF")}},
    constexprs={"R": R, "C": C, "FROM": FROM, "OF": OF},
    args=[Arg("x", IN, "bfloat16", (1, R * C), SCRATCHPAD), Arg("y", OUT, "bfloat16", (R, OF), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=0, atol=0,
)
