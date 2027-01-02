"""Rows of x where m, a tensor of bool in the scratchpad (Arg.memory), is off, else zero. Breaks if the slot is laid
out in bits, a bool being a byte there as in DRAM, or if a block of more elements than the lanes, which every lane
takes whole, cannot be carried from them."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

M, B, N = 1024, 512, 2048


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_bool(m_ptr, x_ptr, y_ptr, M: tl.constexpr, B: tl.constexpr, N: tl.constexpr):
        cols = tl.arange(0, N)[None, :]
        for first in range(0, M, B):
            rows = first + tl.arange(0, B)[:, None]
            off = tl.load(m_ptr + rows) != 0
            x = tl.load(x_ptr + rows * N + cols).to(tl.float32)
            tl.store(y_ptr + rows * N + cols, tl.where(off, 0.0, x).to(tl.bfloat16))

    return tile_scratchpad_argument_bool


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"m": torch.randint(0, 2, (M, 1), generator=g).to(torch.bool),
            "x": torch.randn(M, N, generator=g).to(torch.bfloat16), "y": torch.zeros(M, N, dtype=torch.bfloat16)}


def reference(inputs):
    return {"y": inputs["x"].masked_fill(inputs["m"], 0.0)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_bool", kernel=kernel,
    signature={"m_ptr": "*i1", "x_ptr": "*bf16", "y_ptr": "*bf16", "M": "constexpr", "B": "constexpr",
               "N": "constexpr"},
    constexprs={"M": M, "B": B, "N": N},
    args=[Arg("m", IN, "bool", (M, 1), SCRATCHPAD),
          Arg("x", IN, "bfloat16", (M, N)), Arg("y", INOUT, "bfloat16", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
