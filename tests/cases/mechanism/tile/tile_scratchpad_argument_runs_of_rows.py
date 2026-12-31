"""A dot's x in the scratchpad, S runs of R rows out of runs of R + G: the unit takes the rows where they lie, at each
of two offsets, over runs a pitch apart."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

S, R, G, N, K = 4, 256, 16, 128, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def scratchpad_argument_runs_of_rows(x_ptr, w_ptr, y_ptr, S: tl.constexpr, R: tl.constexpr, G: tl.constexpr,
                                         N: tl.constexpr, K: tl.constexpr):
        s, r, k, n = tl.arange(0, S), tl.arange(0, R), tl.arange(0, K), tl.arange(0, N)
        w = tl.load(w_ptr + k[:, None] * N + n[None, :])
        acc = tl.zeros((S * R, N), tl.float32)
        for at in tl.static_range(2):
            x = tl.load(x_ptr + (s[:, None, None] * (R + G) + r[None, :, None] + at * G) * K + k[None, None, :])
            acc = tl.dot(x.reshape(S * R, K), w, acc)
        tl.store(y_ptr + tl.arange(0, S * R)[:, None] * N + n[None, :], acc)

    return scratchpad_argument_runs_of_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(S * (R + G) * K, generator=g).to(torch.bfloat16),
            "w": torch.randn(K * N, generator=g).to(torch.bfloat16)}


def reference(inputs):
    x, w = inputs["x"].reshape(S, R + G, K).float(), inputs["w"].reshape(K, N).float()
    return {"y": ((x[:, :R] + x[:, G:]).reshape(S * R, K) @ w).reshape(-1)}


SPEC = KernelSpec(
    name="scratchpad_argument_runs_of_rows", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*fp32", "S": "constexpr", "R": "constexpr",
               "G": "constexpr", "N": "constexpr", "K": "constexpr"},
    constexprs={"S": S, "R": R, "G": G, "N": N, "K": K},
    args=[Arg("x", IN, "bfloat16", (S * (R + G) * K,), "scratchpad", (K, S * (R + G)), (1, K)),
          Arg("w", IN, "bfloat16", (K * N,)),
          Arg("y", OUT, "float32", (S * R * N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-2,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.dot": 2, "floordiv": 1, "pytorchsim.strided_load": 0}},
)
