"""The rows of each group of a table times w, stored in y, in the scratchpad (Arg.memory), by whole blocks of B rows of
which only the group's are written, the first row of the next group read a step ahead. Breaks if the product is stored
in a tile of its own first: the dot writes the slot, the rows of other groups as they are."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

B, K, N, ENDS = 128, 256, 512, (0, 100, 300, 512)


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_product_of_a_group_s_rows(x_ptr, w_ptr, s_ptr, y_ptr, G: tl.constexpr,
                                                           B: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
        k, n = tl.arange(0, K), tl.arange(0, N)
        w = tl.load(w_ptr + k[:, None] * N + n[None, :])
        start = tl.maximum(tl.load(s_ptr), 0)
        block = start // B * B
        for g in range(0, G):
            end = tl.maximum(tl.load(s_ptr + g + 1), 0)
            for first in range(0, end - block, B):
                row = block + first + tl.arange(0, B)[:, None]
                y = tl.dot(tl.load(x_ptr + row * K + k[None, :]), w)
                tl.store(y_ptr + row * N + n[None, :], y.to(tl.bfloat16), mask=(row >= start) & (row < end))
            start, block = end, end // B * B

    return tile_scratchpad_argument_product_of_a_group_s_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    draw = lambda *shape: torch.randint(-2, 3, shape, generator=g).to(torch.bfloat16)
    return {"x": draw(ENDS[-1] + B, K), "w": draw(K, N), "s": torch.tensor(ENDS, dtype=torch.int32),
            "y": draw(ENDS[-1] + B, N)}


def reference(inputs):
    y = inputs["y"].clone()
    y[:ENDS[-1]] = (inputs["x"][:ENDS[-1]].float() @ inputs["w"].float()).to(y.dtype)
    return {"y": y}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_product_of_a_group_s_rows", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "s_ptr": "*i32", "y_ptr": "*bf16", "G": "constexpr",
               "B": "constexpr", "K": "constexpr", "N": "constexpr"},
    constexprs={"G": len(ENDS) - 1, "B": B, "K": K, "N": N},
    args=[Arg("x", IN, "bfloat16", (ENDS[-1] + B, K)), Arg("w", IN, "bfloat16", (K, N)),
          Arg("s", IN, "int32", (len(ENDS),)), Arg("y", INOUT, "bfloat16", (ENDS[-1] + B, N), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"memref<512x128xbf16, 1>": 0}},
)
