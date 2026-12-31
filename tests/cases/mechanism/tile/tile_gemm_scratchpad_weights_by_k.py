"""x @ w.T with x and w in the scratchpad (Arg.memory), w a row an output feature as torch.nn.Linear keeps it, so its
slot has K over the lanes. Breaks if w is laid out anew with N there: the matrix unit takes it transposed."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, K, N = 128, 256, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_scratchpad_weights_by_k(x_ptr, w_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
        m, k, n = tl.arange(0, M), tl.arange(0, K), tl.arange(0, N)
        tl.store(y_ptr + m[:, None] * N + n[None, :], tl.dot(
            tl.load(x_ptr + m[:, None] * K + k[None, :]), tl.load(w_ptr + n[None, :] * K + k[:, None])))

    return tile_gemm_scratchpad_weights_by_k


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M, K, generator=g).to(torch.bfloat16),
            "w": torch.randn(N, K, generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"y": inputs["x"].float().reshape(M, K) @ inputs["w"].float().reshape(N, K).t()}


SPEC = KernelSpec(
    name="tile_gemm_scratchpad_weights_by_k", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*fp32", "M": "constexpr", "K": "constexpr",
               "N": "constexpr"},
    constexprs={"M": M, "K": K, "N": N},
    args=[Arg("x", IN, "bfloat16", (M, K), SCRATCHPAD), Arg("w", IN, "bfloat16", (N, K), SCRATCHPAD),
          Arg("y", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 1, "pytorchsim.convert_layout": 0}},
)
