"""The rows of each group of a table times w, x in the scratchpad (Arg.memory), whole blocks of B rows read a step
ahead into two tiles in turn, a group's first two with the group before. Breaks if those tiles are copies: a dot
reads the slot where its rows are."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

B, K, N, ENDS = 128, 256, 512, (0, 384, 512, 1152)


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_read_ahead_in_turn(x_ptr, w_ptr, s_ptr, y_ptr, G: tl.constexpr, B: tl.constexpr,
                                                    K: tl.constexpr, N: tl.constexpr):
        k, n = tl.arange(0, K), tl.arange(0, N)
        w = tl.load(w_ptr + k[:, None] * N + n[None, :])
        first = tl.maximum(tl.load(s_ptr), 0) // B * B
        high = tl.load(s_ptr + 1) - first
        a = tl.load(x_ptr + (first + tl.arange(0, B))[:, None] * K + k[None, :], mask=0 < high, other=0.0)
        b = tl.load(x_ptr + (first + B + tl.arange(0, B))[:, None] * K + k[None, :], mask=B < high, other=0.0)
        for g in range(0, G):
            after = tl.maximum(tl.load(s_ptr + g + 1), 0) // B * B
            rows = tl.load(s_ptr + g + 2) - after
            c = tl.load(x_ptr + (after + tl.arange(0, B))[:, None] * K + k[None, :], mask=0 < rows, other=0.0)
            d = tl.load(x_ptr + (after + B + tl.arange(0, B))[:, None] * K + k[None, :], mask=B < rows, other=0.0)
            for m in range(0, high, 2 * B):
                row = first + m + tl.arange(0, B)[:, None]
                tl.store(y_ptr + row * N + n[None, :], tl.dot(a, w).to(tl.bfloat16))
                ahead = first + (m + 2 * B) + tl.arange(0, B)[:, None]
                a = tl.load(x_ptr + ahead * K + k[None, :], mask=m + 2 * B < high, other=0.0)
                if high > m + B:
                    tl.store(y_ptr + (row + B) * N + n[None, :], tl.dot(b, w).to(tl.bfloat16))
                ahead = first + (m + 3 * B) + tl.arange(0, B)[:, None]
                b = tl.load(x_ptr + ahead * K + k[None, :], mask=m + 3 * B < high, other=0.0)
            first, high, a, b = after, rows, c, d

    return tile_scratchpad_argument_read_ahead_in_turn


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    draw = lambda *shape: torch.randint(-2, 3, shape, generator=g).to(torch.bfloat16)
    return {"x": draw(ENDS[-1], K), "w": draw(K, N), "s": torch.tensor((*ENDS, ENDS[-1]), dtype=torch.int32),
            "y": draw(ENDS[-1], N)}


def reference(inputs):
    return {"y": (inputs["x"].float() @ inputs["w"].float()).to(inputs["y"].dtype)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_read_ahead_in_turn", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "s_ptr": "*i32", "y_ptr": "*bf16", "G": "constexpr",
               "B": "constexpr", "K": "constexpr", "N": "constexpr"},
    constexprs={"G": len(ENDS) - 1, "B": B, "K": K, "N": N},
    args=[Arg("x", IN, "bfloat16", (ENDS[-1], K), SCRATCHPAD), Arg("w", IN, "bfloat16", (K, N)),
          Arg("s", IN, "int32", (len(ENDS) + 1,)), Arg("y", INOUT, "bfloat16", (ENDS[-1], N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"memref<256x128xbf16, 1>": 0}},
)
