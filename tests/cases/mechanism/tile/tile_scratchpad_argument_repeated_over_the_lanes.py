"""x, Q matrices, plus t, one matrix in the scratchpad (Arg.memory), times w, as a batched matmul adds one matrix to each
of a batch: the lanes run over the batch, along which t steps nothing. Breaks if t is read by a view that steps nothing
along the lanes, which is no memref."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

Q, M, N, K = 256, 64, 128, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_repeated_over_the_lanes(x_ptr, t_ptr, w_ptr, y_ptr, Q: tl.constexpr, M: tl.constexpr,
                                                         N: tl.constexpr, K: tl.constexpr):
        q, m = tl.arange(0, Q)[:, None, None], tl.arange(0, M)[None, :, None]
        n, k = tl.arange(0, N)[None, None, :], tl.arange(0, K)
        at = q * (M * K) + m * K + k[None, None, :]
        a = tl.load(x_ptr + at) + tl.load(t_ptr + at % (M * K))
        b = tl.load(w_ptr + q * (K * N) + k[None, :, None] * N + n)
        y = tl.zeros((Q, M, N), dtype=tl.float32)
        y += tl.dot(a, b)
        tl.store(y_ptr + q * (M * N) + m * N + n, y)

    return tile_scratchpad_argument_repeated_over_the_lanes


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(Q, M, K, generator=g), "t": torch.randn(M, K, generator=g),
            "w": torch.randn(Q, K, N, generator=g)}


def reference(inputs):
    return {"y": (inputs["x"] + inputs["t"]) @ inputs["w"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_repeated_over_the_lanes", kernel=kernel,
    signature={"x_ptr": "*fp32", "t_ptr": "*fp32", "w_ptr": "*fp32", "y_ptr": "*fp32", "Q": "constexpr",
               "M": "constexpr", "N": "constexpr", "K": "constexpr"},
    constexprs={"Q": Q, "M": M, "N": N, "K": K},
    args=[Arg("x", IN, "float32", (Q, M, K)), Arg("t", IN, "float32", (M, K), SCRATCHPAD),
          Arg("w", IN, "float32", (Q, K, N)), Arg("y", OUT, "float32", (Q, M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-1,
)
