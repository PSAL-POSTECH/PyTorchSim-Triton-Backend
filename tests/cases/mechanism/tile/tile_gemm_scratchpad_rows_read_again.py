"""(x @ w) * s for the 100 rows of x in a tile of 128, as Inductor's mm template writes it: the rows past the last are
the first ones again (row % M), masked off where the product is stored, and s is one row for all of them; every tensor
in the scratchpad (Arg.memory). Breaks if the tile of x, w or s is laid out anew."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, K, N, B = 100, 128, 256, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_scratchpad_rows_read_again(x_ptr, w_ptr, s_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr,
                                             N: tl.constexpr, B: tl.constexpr):
        m, k, n = tl.program_id(0) * B + tl.arange(0, B), tl.arange(0, K), tl.arange(0, N)
        acc = tl.dot(tl.load(x_ptr + (m % M)[:, None] * K + k[None, :]), tl.load(w_ptr + k[:, None] * N + n[None, :]))
        s = tl.load(s_ptr + n)[None, :].to(tl.float32)
        tl.store(y_ptr + m[:, None] * N + n[None, :], acc * s, mask=(m < M)[:, None])

    return tile_gemm_scratchpad_rows_read_again


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M, K, generator=g).to(torch.bfloat16),
            "w": torch.randn(K, N, generator=g).to(torch.bfloat16),
            "s": torch.rand(N, generator=g).to(torch.bfloat16)}


def reference(inputs):
    x = {k: v.float() for k, v in inputs.items()}
    return {"y": x["x"].reshape(M, K) @ x["w"].reshape(K, N) * x["s"]}


SPEC = KernelSpec(
    name="tile_gemm_scratchpad_rows_read_again", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "s_ptr": "*bf16", "y_ptr": "*fp32", "M": "constexpr",
               "K": "constexpr", "N": "constexpr", "B": "constexpr"},
    constexprs={"M": M, "K": K, "N": N, "B": B},
    args=[Arg("x", IN, "bfloat16", (M, K), SCRATCHPAD), Arg("w", IN, "bfloat16", (K, N), SCRATCHPAD),
          Arg("s", IN, "bfloat16", (N,), SCRATCHPAD), Arg("y", OUT, "float32", (M, N), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 0, "pytorchsim.convert_layout": 0}},
)
