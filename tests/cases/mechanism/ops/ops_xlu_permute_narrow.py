"""A bf16 row regrouped across the lanes: the element crosses the unit at its own width.

WHAT IT PINS. The unit's pushes and pops take 8-, 16- and 32-bit elements (examples/tpu/xlu.hpp
check_fields), a push of `vl` elements moving `vl` slots at the bytes of its width. A narrow element
pushed at its own width keeps its bits: the pop writes the same 16 bits back, which the exact maxima
below read. Widened to 32 bits it would cross as a word, twice the bytes, with an extend before
and a truncate after.

    p   a bf16 row of 32 regrouped to (2, 16), each row's max: the regroup is a permute of a loop result

WHY THE LOOP. A layout op on a loop RESULT is not absorbed into its producer or its load
(ops_xlu_transpose_i64), so the move reaches the unit. (An i8 loop result is not taken here: a
loop-carried i8 tile is refused before the layouts, by triton-to-structured.)

torch equivalent: v.reshape(2, 16).amax(1) after three accumulations.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N, ROWS, STEPS = 32, 2, 3
COLS = N // ROWS


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_xlu_permute_narrow_kernel(x_ptr, p_ptr, N: tl.constexpr,
                                      ROWS: tl.constexpr, STEPS: tl.constexpr):
        COLS: tl.constexpr = N // ROWS
        offs = tl.arange(0, N)
        v = tl.zeros((N,), dtype=tl.bfloat16)
        for i in range(0, STEPS):
            v = v + tl.load(x_ptr + offs)
        m = tl.reshape(v, (ROWS, COLS))
        tl.store(p_ptr + tl.arange(0, ROWS), tl.max(m, axis=1))

    return ops_xlu_permute_narrow_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(N, generator=g).to(torch.bfloat16)}


def _accumulated(torch, x):
    v = torch.zeros_like(x)
    for i in range(STEPS):
        v = v + x
    return v


def reference(inputs):
    import torch
    v = _accumulated(torch, inputs["x"]).reshape(ROWS, COLS)
    return {"p": v.amax(1)}


SPEC = KernelSpec(
    name="ops_xlu_permute_narrow_kernel", kernel=kernel,
    signature={"x_ptr": "*bf16", "p_ptr": "*bf16",
               "N": "constexpr", "ROWS": "constexpr", "STEPS": "constexpr"},
    constexprs={"N": N, "ROWS": ROWS, "STEPS": STEPS},
    args=[Arg("x", IN, "bfloat16", (N,)), Arg("p", OUT, "bfloat16", (ROWS,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    # the regroup reaches the unit; otherwise nothing here crosses it
    expect_ir={"passes/3-target-specific/04-tpu-lower-convert-layout.mlir": {
        '<{mode = "permute"}> : (vector<1xi16>, i64)': 1, '<{mode = "permute"}> : (i64) -> vector<1xi16>': 1}},
)
