"""A convolution of stride 2 along the rows of x, held in the scratchpad (Arg.memory): every second row of x from one
before its first and from one behind it on, a zero row where x has none, times w and v. Breaks if the rows are copied
together before the dots, or if a zero row is read from beside x."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, M, K, N = 64, 32, 128, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_scratchpad_padded_rows_apart(x_ptr, w_ptr, v_ptr, y_ptr, R: tl.constexpr, M: tl.constexpr,
                                               K: tl.constexpr, N: tl.constexpr):
        m, k, n = tl.arange(0, M), tl.arange(0, K), tl.arange(0, N)
        before, behind = 2 * m - 1, 2 * m + 3
        x = tl.load(x_ptr + before[:, None] * K + k[None, :], mask=((before >= 0) & (before < R))[:, None], other=0.0)
        z = tl.load(x_ptr + behind[:, None] * K + k[None, :], mask=((behind >= 0) & (behind < R))[:, None], other=0.0)
        w, v = tl.load(w_ptr + k[:, None] * N + n[None, :]), tl.load(v_ptr + k[:, None] * N + n[None, :])
        tl.store(y_ptr + m[:, None] * N + n[None, :], tl.dot(z, v, tl.dot(x, w)))

    return tile_gemm_scratchpad_padded_rows_apart


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {name: torch.randint(-8, 9, shape, generator=g).to(torch.bfloat16)
            for name, shape in (("x", (R, K)), ("w", (K, N)), ("v", (K, N)))}


def reference(inputs):
    import torch
    x, w, v = (inputs[name].float().reshape(-1, K) for name in "xwv")
    x = torch.nn.functional.pad(x, (0, 0, 1, 3))
    return {"y": x[:2 * M:2] @ w + x[4:4 + 2 * M:2] @ v}


SPEC = KernelSpec(
    name="tile_gemm_scratchpad_padded_rows_apart", kernel=kernel,
    signature={**{f"{p}_ptr": "*bf16" for p in "xwv"}, "y_ptr": "*fp32", **{k: "constexpr" for k in "RMKN"}},
    constexprs={"R": R, "M": M, "K": K, "N": N},
    args=[Arg("x", IN, "bfloat16", (R, K), SCRATCHPAD), Arg("w", IN, "bfloat16", (K, N), SCRATCHPAD),
          Arg("v", IN, "bfloat16", (K, N), SCRATCHPAD), Arg("y", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.padded_view": 2}},
)
