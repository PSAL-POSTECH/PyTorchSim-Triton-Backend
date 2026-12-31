"""The rows of x, 98 columns wide and in the scratchpad (Arg.memory), but each program's first 4. Breaks if a tile's
start is only taken for the multiple of a power of two it is (2 here), or its mask, which starts past its first row,
for one of elements before the tensor: both are known from the programs, and the tile is refused."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

P, B, C, CUT = 3, 32, 98, 4


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_start_known(x_ptr, y_ptr, B: tl.constexpr, BC: tl.constexpr, C: tl.constexpr,
                                             CUT: tl.constexpr):
        row, column = tl.arange(0, B)[:, None], tl.arange(0, BC)[None, :]
        at = (tl.program_id(0) * B + row) * C + column
        tl.store(y_ptr + at, tl.load(x_ptr + at, mask=(row >= CUT) & (column < C), other=0.0), mask=column < C)

    return tile_scratchpad_argument_start_known


def make_inputs(torch, seed=0):
    return {"x": torch.randn(P * B, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    y = inputs["x"].reshape(P, B, C).clone()
    y[:, :CUT] = 0
    return {"y": y.reshape(P * B, C)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_start_known", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "B": "constexpr", "BC": "constexpr", "C": "constexpr",
               "CUT": "constexpr"},
    constexprs={"B": B, "BC": 128, "C": C, "CUT": CUT},
    args=[Arg("x", IN, "float32", (P * B, C), SCRATCHPAD), Arg("y", OUT, "float32", (P * B, C))],
    grid=(P,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
