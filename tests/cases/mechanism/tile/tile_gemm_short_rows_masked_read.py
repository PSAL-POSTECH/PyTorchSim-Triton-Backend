"""A bf16 dot of 4 rows against a 128 x 128 B: the matrix unit takes a register of 16 rows a step, so each step's
A is 2 words of the 8 a register holds.

WHAT IT PINS. Each step's A is one read of the register's width that takes only the 2 words, the rest zero (a
masked read), with no read of 2 words put into a zero register after it; every value of C is unchanged.

WHAT WOULD BREAK IT. A read of 2 words and an insert into a zero register (a vector length of 2 for the read, 8 for
the unit, set back and forth each step); or a read that takes the words past the 4 rows, which the padded rows of
the stream would then carry.

torch equivalent: a @ b.
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, K, N = 4, 128, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_short_rows_masked_read_kernel(a_ptr, b_ptr, c_ptr, M: tl.constexpr, K: tl.constexpr,
                                                N: tl.constexpr):
        rm, rk, rn = tl.arange(0, M), tl.arange(0, K), tl.arange(0, N)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :])
        b = tl.load(b_ptr + rk[:, None] * N + rn[None, :])
        tl.store(c_ptr + rm[:, None] * N + rn[None, :], tl.dot(a, b, out_dtype=tl.float32))

    return tile_gemm_short_rows_masked_read_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(M, K, generator=g).to(torch.bfloat16),
            "b": torch.randn(K, N, generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"c": inputs["a"].float() @ inputs["b"].float()}


SPEC = KernelSpec(
    name="tile_gemm_short_rows_masked_read_kernel", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*fp32", "M": "constexpr", "K": "constexpr",
               "N": "constexpr"},
    constexprs={"M": M, "K": K, "N": N},
    args=[Arg("a", IN, "bfloat16", (M, K)), Arg("b", IN, "bfloat16", (K, N)), Arg("c", OUT, "float32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
    expect_ir={"passes/3-target-specific/05-tpu-lower-dot.mlir": {"vector.insert_strided_slice": 0}},
)
