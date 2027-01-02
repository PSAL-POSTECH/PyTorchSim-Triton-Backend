"""bf16[64,32,1] in lane 0 copied to a slot with its 64 rows over the lanes, and a vector of 64 written to lane 0, as
XLA's copies behind a slice and before a pad do. Breaks if a tile's lanes are taken for the slot's."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

ROWS, COLS = 64, 32


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def layout_slot_of_one_lane_turned(x_ptr, v_ptr, o_ptr, w_ptr, ROWS: tl.constexpr, COLS: tl.constexpr):
        r, c = tl.arange(0, ROWS), tl.arange(0, COLS)
        at = r[:, None] * COLS + c[None, :]
        tl.store(o_ptr + at, tl.load(x_ptr + at))
        tl.store(w_ptr + r, tl.load(v_ptr + r))

    return layout_slot_of_one_lane_turned


def make_inputs(torch, seed=0):
    made = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(ROWS, COLS, generator=made).bfloat16(), "v": torch.randn(ROWS, generator=made)}


def reference(inputs):
    return {"o": inputs["x"], "w": inputs["v"]}


SPEC = KernelSpec(
    name="layout_slot_of_one_lane_turned", kernel=kernel,
    signature={"x_ptr": "*bf16", "v_ptr": "*fp32", "o_ptr": "*bf16", "w_ptr": "*fp32", "ROWS": "constexpr",
               "COLS": "constexpr"},
    constexprs={"ROWS": ROWS, "COLS": COLS},
    args=[Arg("x", IN, "bfloat16", (ROWS, COLS), SCRATCHPAD, sizes=(ROWS, COLS, 1), strides=(COLS, 1, 1), assigned=True),
          Arg("v", IN, "float32", (ROWS,), SCRATCHPAD),
          Arg("o", OUT, "bfloat16", (ROWS, COLS), SCRATCHPAD, sizes=(COLS, ROWS), strides=(1, COLS), assigned=True),
          Arg("w", OUT, "float32", (ROWS,), SCRATCHPAD, sizes=(ROWS, 1), strides=(1, 1), assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
