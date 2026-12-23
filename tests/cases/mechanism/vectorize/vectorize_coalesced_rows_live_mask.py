"""Pins the coalescing of a lane's rows with its vector under a mask that reads the row index: [1024, 4] over 128
lanes leaves each lane 8 rows of 4, one contiguous run of 32, so the scale and the live mask are one vector<32xf32>
whose row index is the position delinearized (position / 4 * 128 + lane). Breaks if the mask goes back to 8 trips
of vector<4xf32>, or if the delinearized index names any row but its own."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, C = 1024, 4
LIVE = 700
SCALE = 0.125


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def coalesced_rows_live_mask(x_ptr, y_ptr, n, R: tl.constexpr, C: tl.constexpr):
        rows = tl.arange(0, R)
        rc = rows[:, None] * C + tl.arange(0, C)[None, :]
        tl.store(y_ptr + rc, tl.where(rows[:, None] < n, tl.load(x_ptr + rc) * 0.125, -1e30))

    return coalesced_rows_live_mask


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, C, generator=g, dtype=torch.float32)}


def reference(inputs):
    s = inputs["x"] * SCALE
    s[LIVE:] = -1e30
    return {"y": s}


SPEC = KernelSpec(
    name="coalesced_rows_live_mask", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "n": "i32", "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (R, C)), Arg("y", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    extra={"scalar_args": [("n", "int32_t")], "scalar_values": {"n": LIVE}},
    expect_ir={"2-target-independent.mlir": {"arith.divui": 1, "vector<4xf32>": 0}},
)
