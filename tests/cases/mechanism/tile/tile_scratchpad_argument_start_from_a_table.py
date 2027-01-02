"""The rows of each group of a table doubled into y, in the scratchpad (Arg.memory), by whole blocks of B rows of which
only the group's are stored. Breaks if a block that starts at a row read at run time, never a negative one, is refused
for its mask, which starts past its first row, as one of elements before the tensor."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

B, C, ENDS = 128, 512, (0, 100, 300, 512)


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_start_from_a_table(x_ptr, s_ptr, y_ptr, G: tl.constexpr, B: tl.constexpr,
                                                    C: tl.constexpr):
        column = tl.arange(0, C)[None, :]
        for g in range(0, G):
            start, end = tl.maximum(tl.load(s_ptr + g), 0), tl.load(s_ptr + g + 1)
            for first in range(start // B * B, end, B):
                row = first + tl.arange(0, B)[:, None]
                x = tl.load(x_ptr + row * C + column)
                tl.store(y_ptr + row * C + column, 2 * x, mask=(row >= start) & (row < end))

    return tile_scratchpad_argument_start_from_a_table


def make_inputs(torch, seed=0):
    return {"x": torch.randn(ENDS[-1], C, generator=torch.Generator().manual_seed(seed)),
            "s": torch.tensor(ENDS, dtype=torch.int32), "y": torch.zeros(ENDS[-1], C)}


def reference(inputs):
    return {"y": 2 * inputs["x"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_start_from_a_table", kernel=kernel,
    signature={"x_ptr": "*fp32", "s_ptr": "*i32", "y_ptr": "*fp32", "G": "constexpr", "B": "constexpr",
               "C": "constexpr"},
    constexprs={"G": len(ENDS) - 1, "B": B, "C": C},
    args=[Arg("x", IN, "float32", (ENDS[-1], C)), Arg("s", IN, "int32", (len(ENDS),)),
          Arg("y", INOUT, "float32", (ENDS[-1], C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
