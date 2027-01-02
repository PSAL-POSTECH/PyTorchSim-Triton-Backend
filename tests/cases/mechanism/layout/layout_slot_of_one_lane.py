"""f32[64,32,1] with its unit dimension over the lanes, as XLA has the part a slice-scatter writes: computed from two
elements of each row of f32[64,32,64], all in lane 0. Breaks if a tile's columns are stored over the lanes there."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

ROWS, COLS, WIDTH = 32, 64, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def layout_slot_of_one_lane(x_ptr, o_ptr, ROWS: tl.constexpr, COLS: tl.constexpr, WIDTH: tl.constexpr):
        r, c = tl.arange(0, ROWS)[:, None], tl.arange(0, COLS)[None, :]
        at = x_ptr + (r * COLS + c) * WIDTH
        x, y = tl.load(at), tl.load(at + 1)
        tl.store(o_ptr + r * COLS + c, y + x * y)

    return layout_slot_of_one_lane


def make_inputs(torch, seed=0):
    return {"x": torch.randn(ROWS, COLS, WIDTH, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    x = inputs["x"]
    return {"o": x[..., 1] + x[..., 0] * x[..., 1]}


SPEC = KernelSpec(
    name="layout_slot_of_one_lane", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "ROWS": "constexpr", "COLS": "constexpr", "WIDTH": "constexpr"},
    constexprs={"ROWS": ROWS, "COLS": COLS, "WIDTH": WIDTH},
    args=[Arg("x", IN, "float32", (ROWS, COLS, WIDTH), SCRATCHPAD, sizes=(COLS, ROWS, WIDTH),
              strides=(WIDTH, COLS * WIDTH, 1), assigned=True),
          Arg("o", OUT, "float32", (ROWS, COLS), SCRATCHPAD, sizes=(COLS, ROWS, 1), strides=(1, COLS, 1),
              assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
