"""A loop of dots on tiles of eight rows, which the matrix unit takes in groups, whose loads start trips ahead of it.
Breaks it: the views of a tile's groups that the trip taken out ahead of the loop makes in a loop of its own are made
again at the head of the pipelined loop, where nothing computes their starts (the compiler crashes)."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, K, BLOCK_K = 8, 128, 8192, 2048


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_dot_row_groups_pipelined_kernel(a_ptr, b_ptr, o_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                                             BLOCK_K: tl.constexpr):
        rows, cols, inner = tl.arange(0, M), tl.arange(0, N), tl.arange(0, BLOCK_K)
        total = tl.zeros((M, N), dtype=tl.float32)
        for k in range(0, K, BLOCK_K):
            a = tl.load(a_ptr + rows[:, None] * K + (k + inner)[None, :])
            b = tl.load(b_ptr + (k + inner)[:, None] * N + cols[None, :])
            total += tl.dot(a, b, out_dtype=tl.float32)
        tl.store(o_ptr + rows[:, None] * N + cols[None, :], total.to(tl.bfloat16))

    return loop_dot_row_groups_pipelined_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn((M, K), generator=g).to(torch.bfloat16),
            "b": torch.randn((K, N), generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    return {"o": (inputs["a"].float() @ inputs["b"].float()).to(torch.bfloat16)}


SPEC = KernelSpec(
    name="loop_dot_row_groups_pipelined_kernel", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "o_ptr": "*bf16",
               **{n: "constexpr" for n in ("M", "N", "K", "BLOCK_K")}},
    constexprs={"M": M, "N": N, "K": K, "BLOCK_K": BLOCK_K},
    args=[Arg("a", IN, "bfloat16", (M, K)), Arg("b", IN, "bfloat16", (K, N)), Arg("o", OUT, "bfloat16", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=8e-3, atol=1e-2,
)
