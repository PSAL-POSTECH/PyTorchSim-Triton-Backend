"""(x @ w) * s, s read as one row [1, N] for all the rows of the product, as Inductor's mm template reads the channel
vectors of a batch norm; every tensor in the scratchpad (Arg.memory). Breaks if the product is laid out anew: s, whose
layout has no place for the rows, is not what decides it."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, K, N = 128, 128, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_scratchpad_times_a_row(x_ptr, w_ptr, s_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr,
                                         N: tl.constexpr):
        m, k, n = tl.arange(0, M)[:, None], tl.arange(0, K), tl.arange(0, N)[None, :]
        acc = tl.dot(tl.load(x_ptr + m * K + k[None, :]), tl.load(w_ptr + k[:, None] * N + n))
        tl.store(y_ptr + m * N + n, acc * tl.load(s_ptr + n).to(tl.float32))

    return tile_gemm_scratchpad_times_a_row


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M, K, generator=g).to(torch.bfloat16),
            "w": torch.randn(K, N, generator=g).to(torch.bfloat16),
            "s": torch.rand(N, generator=g).to(torch.bfloat16)}


def reference(inputs):
    x = {k: v.float() for k, v in inputs.items()}
    return {"y": x["x"].reshape(M, K) @ x["w"].reshape(K, N) * x["s"]}


SPEC = KernelSpec(
    name="tile_gemm_scratchpad_times_a_row", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "s_ptr": "*bf16", "y_ptr": "*fp32", "M": "constexpr",
               "K": "constexpr", "N": "constexpr"},
    constexprs={"M": M, "K": K, "N": N},
    args=[Arg("x", IN, "bfloat16", (M, K), SCRATCHPAD), Arg("w", IN, "bfloat16", (K, N), SCRATCHPAD),
          Arg("s", IN, "bfloat16", (N,), SCRATCHPAD), Arg("y", OUT, "float32", (M, N), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 0, "pytorchsim.convert_layout": 0}},
)
