"""A 5-d gather legalize-transfers peels into a loop (wait after it), masked off its gather axis by a runtime
`e < hi`: the DMA is sized in its loop and the barrier after it is guarded by the same clamp, and the snapshot is
one entry per row (capacity [2] in 3-target-specific: the gather axis, its record taken before the peel loop)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

V, A, B, C, D, E, EL = 6, 2, 2, 2, 4, 32, 8
SA, SB, SC, SD = 1000, 300, 100, 40
NX = SA * (V - 1) + SB * (B - 1) + SC * (C - 1) + SD * (D - 1) + E - EL


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def gather_tog_off_axis_mask_sized_across_its_loop(x_ptr, idx_ptr, y_ptr, hi, A: tl.constexpr, B: tl.constexpr,
                                              C: tl.constexpr, D: tl.constexpr, E: tl.constexpr,
                                              SA: tl.constexpr, SB: tl.constexpr,
                                              SC: tl.constexpr, SD: tl.constexpr):
        r = tl.load(idx_ptr + tl.arange(0, A))[:, None, None, None, None]
        a = tl.arange(0, A)[:, None, None, None, None]
        b = tl.arange(0, B)[None, :, None, None, None]
        c = tl.arange(0, C)[None, None, :, None, None]
        d = tl.arange(0, D)[None, None, None, :, None]
        e = tl.arange(0, E)[None, None, None, None, :]
        v = tl.load(x_ptr + r * SA + b * SB + c * SC + d * SD + e, mask=e < hi, other=0.0)
        tl.store(y_ptr + (((a * B + b) * C + c) * D + d) * E + e, v)

    return gather_tog_off_axis_mask_sized_across_its_loop


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(NX, generator=g), "idx": torch.tensor([5, 2], dtype=torch.int32)}


def reference(inputs):
    import torch
    x, idx = inputs["x"], inputs["idx"].long()
    y = torch.zeros(A, B, C, D, E)
    for a in range(A):
        for b in range(B):
            for c in range(C):
                for d in range(D):
                    base = idx[a] * SA + b * SB + c * SC + d * SD
                    y[a, b, c, d, :E - EL] = x[base:base + E - EL]
    return {"y": y.reshape(-1)}


SPEC = KernelSpec(
    name="gather_tog_off_axis_mask_sized_across_its_loop", kernel=kernel,
    signature={"x_ptr": "*fp32", "idx_ptr": "*i32", "y_ptr": "*fp32", "hi": "i32", "A": "constexpr", "B": "constexpr",
               "C": "constexpr", "D": "constexpr", "E": "constexpr", "SA": "constexpr", "SB": "constexpr",
               "SC": "constexpr", "SD": "constexpr"},
    constexprs={"A": A, "B": B, "C": C, "D": D, "E": E, "SA": SA, "SB": SB, "SC": SC, "SD": SD},
    args=[Arg("x", IN, "float32", (NX,)), Arg("idx", IN, "int32", (A,)), Arg("y", OUT, "float32", (A * B * C * D * E,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    extra={"scalar_values": {"hi": E - EL}},
    expect_ir={"3-target-specific.mlir": {"capacity = array<i64: 2>": 1}}, expect_stage="togcheck",
)
