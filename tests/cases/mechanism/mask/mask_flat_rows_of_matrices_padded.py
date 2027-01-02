"""The rows of four matrices a tile, read from one run of 160 rows padded to three matrices of 64, the bound compared for
a row and not for its elements. Breaks if the reads of a prefix are not merged by a comparison of fewer elements."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

Q, K, N, ROWS = 3, 64, 128, 160


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_flat_rows_of_matrices_padded(x_ptr, y_ptr, Q: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                                          ROWS: tl.constexpr):
        q, k, n = tl.arange(0, 4)[:, None, None], tl.arange(0, K)[None, :, None], tl.arange(0, N)[None, None, :]
        row = k + K * q
        read = row.to(tl.int64) < ROWS
        x = tl.load(x_ptr + n + N * row, mask=(q < Q) & read, other=0.0)
        tl.store(y_ptr + n + N * row, x, mask=q < Q)

    return mask_flat_rows_of_matrices_padded


def make_inputs(torch, seed=0):
    return {"x": torch.randn(ROWS, N, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    import torch
    return {"y": torch.nn.functional.pad(inputs["x"], (0, 0, 0, Q * K - ROWS)).view(Q, K, N)}


SPEC = KernelSpec(
    name="mask_flat_rows_of_matrices_padded", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "Q": "constexpr", "K": "constexpr", "N": "constexpr",
               "ROWS": "constexpr"},
    constexprs={"Q": Q, "K": K, "N": N, "ROWS": ROWS},
    args=[Arg("x", IN, "float32", (ROWS, N)), Arg("y", OUT, "float32", (Q, K, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
