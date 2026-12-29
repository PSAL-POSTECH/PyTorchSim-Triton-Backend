"""A matmul over K blocks in two loops: at each of the outer's two trips one block and then, in the inner loop, three.
Breaks it: the outer loop's trips are taken out of it, the loop goes, and the inner loop in it is taken apart next."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, K, OUTER, INNER = 32, 32, 16, 2, 3
WIDTH = OUTER * (INNER + 1) * K


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_of_two_trips_around_a_loop_over_k_kernel(a_ptr, b_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr,
                                                      K: tl.constexpr, OUTER: tl.constexpr, INNER: tl.constexpr):
        m, n = tl.arange(0, M)[:, None], tl.arange(0, N)[None, :]
        row, col = tl.arange(0, K)[:, None], tl.arange(0, K)[None, :]
        width = OUTER * (INNER + 1) * K
        c = tl.zeros((M, N), dtype=tl.float32)
        for i in range(OUTER):
            k = i * (INNER + 1) * K
            c = tl.dot(tl.load(a_ptr + m * width + k + col), tl.load(b_ptr + (k + row) * N + n), c)
            for j in range(INNER):
                k += K
                c = tl.dot(tl.load(a_ptr + m * width + k + col), tl.load(b_ptr + (k + row) * N + n), c)
        tl.store(o_ptr + m * N + n, c)

    return loop_of_two_trips_around_a_loop_over_k_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn((M, WIDTH), generator=g).to(torch.bfloat16),
            "b": torch.randn((WIDTH, N), generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"o": inputs["a"].float() @ inputs["b"].float()}


SPEC = KernelSpec(
    name="loop_of_two_trips_around_a_loop_over_k_kernel", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "o_ptr": "*fp32", "M": "constexpr", "N": "constexpr",
               "K": "constexpr", "OUTER": "constexpr", "INNER": "constexpr"},
    constexprs={"M": M, "N": N, "K": K, "OUTER": OUTER, "INNER": INNER},
    args=[Arg("a", IN, "bfloat16", (M, WIDTH)), Arg("b", IN, "bfloat16", (WIDTH, N)),
          Arg("o", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-4,
)
