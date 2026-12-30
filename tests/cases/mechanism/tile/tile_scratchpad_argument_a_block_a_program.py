"""Triton's matmul with its programs in groups, as Inductor's mm template writes it, x in the scratchpad (Arg.memory): a
program reads the rows of block `group * GROUP + pid % size` up to min(start + BLOCK, M) - start, all of them for each
program. Breaks if that bound is taken to cut a tile: it is no view of x's slot then and is copied under a mask."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, K, N, BLOCK, GROUP = 512, 512, 512, 256, 8


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_a_block_a_program(x_ptr, w_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr,
                                                   N: tl.constexpr, BLOCK: tl.constexpr, GROUP: tl.constexpr):
        pid, width = tl.program_id(0), GROUP * (N // BLOCK)
        group = pid // width
        size = min(M // BLOCK - group * GROUP, GROUP)
        m = (group * GROUP + pid % size) * BLOCK + tl.arange(0, BLOCK)
        n = (pid % width) // size * BLOCK + tl.arange(0, BLOCK)
        row = tl.max_contiguous(tl.multiple_of(m % M, BLOCK), BLOCK)
        acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
        for k0 in range(0, K, BLOCK):
            k = k0 + tl.arange(0, BLOCK)
            x = tl.load(x_ptr + row[:, None] * K + k[None, :])
            w = tl.load(w_ptr + k[:, None] * N + n[None, :])
            acc += tl.dot(x, w)
        tl.store(y_ptr + m[:, None] * N + n[None, :], acc, mask=(m[:, None] < M) & (n[None, :] < N))

    return tile_scratchpad_argument_a_block_a_program


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-8, 8, (M, K), generator=g).to(torch.bfloat16),
            "w": torch.randint(-8, 8, (K, N), generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"y": inputs["x"].float() @ inputs["w"].float()}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_a_block_a_program", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*fp32", "M": "constexpr", "K": "constexpr",
               "N": "constexpr", "BLOCK": "constexpr", "GROUP": "constexpr"},
    constexprs={"M": M, "K": K, "N": N, "BLOCK": BLOCK, "GROUP": GROUP},
    args=[Arg("x", IN, "bfloat16", (M, K), SCRATCHPAD), Arg("w", IN, "bfloat16", (K, N)),
          Arg("y", OUT, "float32", (M, N))],
    grid=((M // BLOCK) * (N // BLOCK),), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 2, "arith.select": 0}},
)
