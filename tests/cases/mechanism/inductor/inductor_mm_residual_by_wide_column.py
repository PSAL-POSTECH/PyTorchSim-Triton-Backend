"""Inductor's mm template whose product is added to one of two residuals, by a comparison of the column as an int64: the
comparison is made on the int32 the column is. Breaks if the dot's body holds the column in 64 bits: its bf16 operands
then take more registers than a cast from bf16 makes."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

M, N, K, SPLIT = 128, 256, 128, 96


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mm_residual_by_wide_column(A, B, X, Y, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                                   SPLIT: tl.constexpr):
        rm = tl.program_id(0) * M + tl.arange(0, M)
        rn, rk = tl.arange(0, N), tl.arange(0, K)
        a = tl.load(A + rm[:, None] * K + rk[None, :])
        b = tl.load(B + rk[:, None] * N + rn[None, :])
        at = rm[:, None] * N + rn[None, :]
        x, y = tl.load(X + at).to(tl.float32), tl.load(Y + at).to(tl.float32)
        c = tl.dot(a, b, out_dtype=tl.float32)
        wide = rm[:, None].to(tl.int64)
        tl.store(C + at, (c + tl.where(wide < SPLIT, x, y)).to(tl.bfloat16))

    return mm_residual_by_wide_column


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    shapes = {"a": (M, K), "b": (K, N), "x": (M, N), "y": (M, N)}
    return {n: torch.randn(*s, generator=g).to(torch.bfloat16) for n, s in shapes.items()}


def reference(inputs):
    import torch
    a, b, x, y = (inputs[n].float() for n in "abxy")
    rows = torch.arange(M)[:, None]
    return {"c": (a @ b + torch.where(rows < SPLIT, x, y)).to(torch.bfloat16)}


SPEC = KernelSpec(
    name="mm_residual_by_wide_column", kernel=kernel,
    signature={"A": "*bf16", "B": "*bf16", "X": "*bf16", "Y": "*bf16", "C": "*bf16", "M": "constexpr",
               "N": "constexpr", "K": "constexpr", "SPLIT": "constexpr"},
    constexprs={"M": M, "N": N, "K": K, "SPLIT": SPLIT},
    args=[Arg("a", IN, "bfloat16", (M, K)), Arg("b", IN, "bfloat16", (K, N)), Arg("x", IN, "bfloat16", (M, N)),
          Arg("y", IN, "bfloat16", (M, N)), Arg("c", OUT, "bfloat16", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-1,
)
