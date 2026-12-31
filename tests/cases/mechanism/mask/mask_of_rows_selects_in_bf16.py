"""Rows of x where a mask of one value a row is off, else zero, the selection written in fp32. Breaks if the elements
are cast to fp32 and back, which a selection does not need, or if the mask is held once an element and not once a
row."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, Arg, KernelSpec

M, B, N = 1024, 512, 2048


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_of_rows_selects_in_bf16(m_ptr, x_ptr, y_ptr, M: tl.constexpr, B: tl.constexpr, N: tl.constexpr):
        cols = tl.arange(0, N)[None, :]
        for first in range(0, M, B):
            rows = first + tl.arange(0, B)[:, None]
            off = tl.load(m_ptr + rows) != 0
            x = tl.load(x_ptr + rows * N + cols).to(tl.float32)
            tl.store(y_ptr + rows * N + cols, tl.where(off, 0.0, x).to(tl.bfloat16))

    return mask_of_rows_selects_in_bf16


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"m": torch.randint(0, 2, (M,), generator=g).to(torch.int8),
            "x": torch.randn(M, N, generator=g).to(torch.bfloat16), "y": torch.zeros(M, N, dtype=torch.bfloat16)}


def reference(inputs):
    return {"y": inputs["x"].masked_fill(inputs["m"][:, None] != 0, 0.0)}


SPEC = KernelSpec(
    name="mask_of_rows_selects_in_bf16", kernel=kernel,
    signature={"m_ptr": "*i8", "x_ptr": "*bf16", "y_ptr": "*bf16", "M": "constexpr", "B": "constexpr",
               "N": "constexpr"},
    constexprs={"M": M, "B": B, "N": N},
    args=[Arg("m", IN, "int8", (M,)), Arg("x", IN, "bfloat16", (M, N)), Arg("y", INOUT, "bfloat16", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"arith.extf": 0, "arith.truncf": 0, "memref<128x512x16xi8, 1>": 0}},
)
