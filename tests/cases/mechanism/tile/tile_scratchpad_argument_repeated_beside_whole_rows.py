"""a and b, R rows of N elements in the scratchpad (Arg.memory) whose rows lie over the lanes, stacked into pairs in
DRAM: each is read as a tile of pairs, its elements repeated. Breaks if the two of a pair lie side by side in a lane's
registers, whose rows then go an element at a time."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, N = 512, 1536


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_repeated_beside_whole_rows(a_ptr, b_ptr, y_ptr, R: tl.constexpr, N: tl.constexpr,
                                                            B: tl.constexpr, C: tl.constexpr):
        c, p = tl.arange(0, C)[None, :, None], tl.arange(0, 2)[None, None, :]
        for first in range(0, R, B):
            r = first + tl.arange(0, B)[:, None, None]
            at = tl.broadcast_to(r * N + c, (B, C, 2))
            a = tl.load(a_ptr + at, mask=(p < 1) & (c < N), other=0.0)
            b = tl.load(b_ptr + at, mask=(p >= 1) & (c < N), other=0.0)
            tl.store(y_ptr + r * N * 2 + c * 2 + p, tl.where(p < 1, a, b), mask=c < N)

    return tile_scratchpad_argument_repeated_beside_whole_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {x: torch.randn(R, N, generator=g).to(torch.bfloat16) for x in "ab"}


def reference(inputs):
    import torch
    return {"y": torch.stack([inputs["a"].reshape(R, N), inputs["b"].reshape(R, N)], -1)}


SLOT = dict(sizes=(R, 24, 64), strides=(N, 64, 1))
SPEC = KernelSpec(
    name="tile_scratchpad_argument_repeated_beside_whole_rows", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "y_ptr": "*bf16", "R": "constexpr", "N": "constexpr",
               "B": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "N": N, "B": 256, "C": 2048},
    args=[Arg("a", IN, "bfloat16", (R, N), SCRATCHPAD, **SLOT), Arg("b", IN, "bfloat16", (R, N), SCRATCHPAD, **SLOT),
          Arg("y", OUT, "bfloat16", (R, N, 2))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.strided_store": 0}},
)
