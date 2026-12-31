"""x, 32 heads of 8 chunks of 64 rows by 64 in the scratchpad (Arg.memory), walked chunk by chunk: tile z is chunk
z // 32 of head z % 32, times s, one value a row, in the order of the tiles. Each lane reads x where it lies. Breaks if
the quotient and the remainder hide the slot's order: the tile is then turned across the lanes."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, C, R, W = 32, 8, 64, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_walked_by_quotient(x_ptr, s_ptr, y_ptr, C: tl.constexpr, R: tl.constexpr,
                                                    W: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
        at = tl.arange(0, R)[None, :, None] * W + tl.arange(0, W)[None, None, :]
        for z0 in range(0, N, B):
            z = z0 + tl.arange(0, B)[:, None, None]
            x = tl.load(x_ptr + (z % 32) * (C * R * W) + (z // 32) * (R * W) + at)
            s = tl.load(s_ptr + z * R + tl.arange(0, R)[None, :, None])
            tl.store(y_ptr + z * (R * W) + at, x * s)

    return tile_scratchpad_argument_walked_by_quotient


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H * C, R, W, generator=g), "s": torch.randn(H * C, R, generator=g)}


def reference(inputs):
    x = inputs["x"].reshape(H, C, R, W).transpose(0, 1).reshape(H * C, R, W)
    return {"y": x * inputs["s"][:, :, None]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_walked_by_quotient", kernel=kernel,
    signature={"x_ptr": "*fp32", "s_ptr": "*fp32", "y_ptr": "*fp32", "C": "constexpr", "R": "constexpr",
               "W": "constexpr", "N": "constexpr", "B": "constexpr"},
    constexprs={"C": C, "R": R, "W": W, "N": H * C, "B": 128},
    args=[Arg("x", IN, "float32", (H * C, R, W), SCRATCHPAD, sizes=(H, C, R, W)), Arg("s", IN, "float32", (H * C, R)),
          Arg("y", OUT, "float32", (H * C, R, W))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.convert_layout": 0}},
)
