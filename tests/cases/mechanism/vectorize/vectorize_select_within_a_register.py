"""The first 5 rows of a tile of one tensor, the next 6 of another, the rest of a third. With the row compared in 32 bits a
register holds 8 rows of a line, with it compared in 16 bits all 16: each is one register's load over another's. Breaks
if the op is cut inside a register, a load and a store for each part of it, or if the core is given a mask for what every
lane and program decides alike."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

LINES, ROWS, LANES, FIRST, SECOND = 64, 16, 128, 5, 11


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra.pytorchsim import lane_layout, layout_constraint

    @triton.jit
    def of_three(a_ptr, b_ptr, c_ptr, at, row, first, second):
        y = tl.where(row < first, tl.load(a_ptr + at), tl.where(row < second, tl.load(b_ptr + at), tl.load(c_ptr + at)))
        return layout_constraint(y, lane_layout([2, 1, 0]))

    @triton.jit
    def vectorize_select_within_a_register(a_ptr, b_ptr, c_ptr, y_ptr, z_ptr, LINES: tl.constexpr, ROWS: tl.constexpr,
                                           LANES: tl.constexpr, FIRST: tl.constexpr, SECOND: tl.constexpr):
        line, row = tl.arange(0, LINES)[:, None, None], tl.arange(0, ROWS)[None, :, None]
        at = (line * ROWS + row) * LANES + tl.arange(0, LANES)[None, None, :]
        tl.store(y_ptr + at, of_three(a_ptr, b_ptr, c_ptr, at, row, FIRST, SECOND))
        first, second = tl.full((1, 1, 1), FIRST, tl.int16), tl.full((1, 1, 1), SECOND, tl.int16)
        tl.store(z_ptr + at, of_three(a_ptr, b_ptr, c_ptr, at, row.to(tl.int16), first, second))

    return vectorize_select_within_a_register


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(LINES, ROWS, LANES, generator=g).bfloat16() for k in "abc"}


def reference(inputs):
    import torch
    a, b, c = (inputs[k] for k in "abc")
    y = torch.cat([a[:, :FIRST], b[:, FIRST:SECOND], c[:, SECOND:]], 1)
    return {"y": y, "z": y}


SPEC = KernelSpec(
    name="vectorize_select_within_a_register", kernel=kernel,
    signature={**{k: "*bf16" for k in ("a_ptr", "b_ptr", "c_ptr", "y_ptr", "z_ptr")},
               **{k: "constexpr" for k in ("LINES", "ROWS", "LANES", "FIRST", "SECOND")}},
    constexprs={"LINES": LINES, "ROWS": ROWS, "LANES": LANES, "FIRST": FIRST, "SECOND": SECOND},
    args=[Arg(k, OUT if k in "yz" else IN, "bfloat16", (LINES, ROWS, LANES), SCRATCHPAD, assigned=True) for k in "abcyz"],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"affine.vector_store": 3},
               "3-target-specific.mlir": {"arith.select": 0, "pytorchsim.in_load": 256}},
)
