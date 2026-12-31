"""A convolution's channels-last weights [N, K, 3, 3] in the scratchpad, K over the lanes: a lane holds the N rows of
one tap after another, so each tap's dot takes its weights where they lie."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, K, T = 64, 512, 256, 9


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def scratchpad_argument_taps_of_channels_last_weights(x_ptr, w_ptr, y_ptr, M: tl.constexpr, N: tl.constexpr,
                                                          K: tl.constexpr, T: tl.constexpr, BN: tl.constexpr):
        m, k = tl.arange(0, M), tl.arange(0, K)
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        x = tl.load(x_ptr + m[:, None] * K + k[None, :])
        acc = tl.zeros((M, BN), tl.float32)
        for t in tl.static_range(T):
            acc += tl.dot(x, tl.load(w_ptr + n[None, :] * K * T + t * K + k[:, None]), out_dtype=tl.float32)
        tl.store(y_ptr + m[:, None] * N + n[None, :], acc)

    return scratchpad_argument_taps_of_channels_last_weights


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M * K, generator=g).to(torch.bfloat16),
            "w": torch.randn(N * K * T, generator=g).to(torch.bfloat16)}


def reference(inputs):
    x, w = inputs["x"].reshape(M, K).float(), inputs["w"].reshape(N, T, K).float()
    return {"y": (x @ w.sum(1).T).reshape(-1)}


SPEC = KernelSpec(
    name="scratchpad_argument_taps_of_channels_last_weights", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*fp32", "M": "constexpr", "N": "constexpr",
               "K": "constexpr", "T": "constexpr", "BN": "constexpr"},
    constexprs={"M": M, "N": N, "K": K, "T": T, "BN": 256},
    args=[Arg("x", IN, "bfloat16", (M * K,)),
          Arg("w", IN, "bfloat16", (N * K * T,), "scratchpad", (N, K, 3, 3), (K * T, 1, 3 * K, K)),
          Arg("y", OUT, "float32", (M * N,))],
    grid=(N // 256,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-2,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.dot": T, "pytorchsim.strided_load": 0}},
)
