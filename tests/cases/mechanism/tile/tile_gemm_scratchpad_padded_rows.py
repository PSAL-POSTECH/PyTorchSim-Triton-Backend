"""Rows of x, held in the scratchpad (Arg.memory), from one before its first or one past it on, a zero row where x has
none: x[-1:] @ w + x[1:] @ v reads both where x has them. Three tiles are copies of their own: one a row of ones pads,
one stored as well as multiplied, one of an x written before the dot reads it. Breaks if a zero row is read from beside
x, or if a copied tile's dot reads x."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, OUT, SCRATCHPAD, Arg, KernelSpec

M, K, N = 64, 128, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def rows(x_ptr, m, k, by: tl.constexpr, other: tl.constexpr, M: tl.constexpr, K: tl.constexpr):
        """x's rows `by` past `m`, `other` where it has none."""
        at = m + by
        return tl.load(x_ptr + at[:, None] * K + k[None, :], mask=((at >= 0) & (at < M))[:, None], other=other)

    @triton.jit
    def tile_gemm_scratchpad_padded_rows(x_ptr, w_ptr, v_ptr, y_ptr, ones_ptr, z_ptr, stored_ptr, old_ptr,
                                         M: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
        m, k, n = tl.arange(0, M), tl.arange(0, K), tl.arange(0, N)
        w, v = tl.load(w_ptr + k[:, None] * N + n[None, :]), tl.load(v_ptr + k[:, None] * N + n[None, :])
        before, past = rows(x_ptr, m, k, -1, 0.0, M, K), rows(x_ptr, m, k, 1, 0.0, M, K)
        tl.store(y_ptr + m[:, None] * N + n[None, :], tl.dot(past, v, tl.dot(before, w)))
        tl.store(ones_ptr + m[:, None] * N + n[None, :], tl.dot(rows(x_ptr, m, k, 2, 1.0, M, K), w))
        z = rows(x_ptr, m, k, -2, 0.0, M, K)
        tl.store(z_ptr + m[:, None] * K + k[None, :], z)
        tl.store(stored_ptr + m[:, None] * N + n[None, :], tl.dot(z, w))
        old = rows(x_ptr, m, k, 3, 0.0, M, K)
        tl.store(x_ptr + m[:, None] * K + k[None, :], z)
        tl.store(old_ptr + m[:, None] * N + n[None, :], tl.dot(old, w))

    return tile_gemm_scratchpad_padded_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {name: torch.randn(*shape, generator=g).to(torch.bfloat16)
            for name, shape in (("x", (M, K)), ("w", (K, N)), ("v", (K, N)))}


def reference(inputs):
    import torch
    x, w, v = (inputs[name].float().reshape(-1, 128) for name in "xwv")

    def rows(by, other=0.0):
        padded = torch.cat([torch.full((4, K), other), x, torch.full((4, K), other)])
        return padded[4 + by:4 + by + M]
    z = rows(-2)
    return {"y": rows(-1) @ w + rows(1) @ v, "ones": rows(2, 1.0) @ w, "z": z.to(torch.bfloat16), "stored": z @ w,
            "x": z.to(torch.bfloat16), "old": rows(3) @ w}


SPEC = KernelSpec(
    name="tile_gemm_scratchpad_padded_rows", kernel=kernel,
    signature={**{f"{p}_ptr": "*bf16" for p in ("x", "w", "v", "z")},
               **{f"{p}_ptr": "*fp32" for p in ("y", "ones", "stored", "old")}, **{k: "constexpr" for k in "MKN"}},
    constexprs={"M": M, "K": K, "N": N},
    args=[Arg("x", INOUT, "bfloat16", (M, K), SCRATCHPAD), Arg("w", IN, "bfloat16", (K, N), SCRATCHPAD),
          Arg("v", IN, "bfloat16", (K, N), SCRATCHPAD), Arg("y", OUT, "float32", (M, N)),
          Arg("ones", OUT, "float32", (M, N)), Arg("z", OUT, "bfloat16", (M, K)),
          Arg("stored", OUT, "float32", (M, N)), Arg("old", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.padded_view": 2}},
)
