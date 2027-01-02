"""x, T rows of H heads of C features in DRAM, times m, one value a row and head, in the scratchpad (Arg.memory): the
tile of m goes from its slot to every lane. Breaks if it is turned in a buffer of its own first, or if a lane copies
what it holds of m from buffer to buffer before it reads it."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

T, H, C = 512, 32, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_scales_rows(x_ptr, m_ptr, y_ptr, T: tl.constexpr, H: tl.constexpr, C: tl.constexpr,
                                             B: tl.constexpr):
        h, c = tl.arange(0, H)[None, :, None], tl.arange(0, C)[None, None, :]
        for t0 in range(0, T, B):
            t = t0 + tl.arange(0, B)[:, None, None]
            x = tl.load(x_ptr + h * (T * C) + t * C + c)
            tl.store(y_ptr + t * (H * C) + h * C + c, x * tl.load(m_ptr + t * H + h))

    return tile_scratchpad_argument_scales_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H, T, C, generator=g), "m": torch.randn(T * H, generator=g)}


def reference(inputs):
    return {"y": (inputs["x"].transpose(0, 1) * inputs["m"].reshape(T, H, 1)).reshape(T * H, C)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_scales_rows", kernel=kernel,
    signature={"x_ptr": "*fp32", "m_ptr": "*fp32", "y_ptr": "*fp32", "T": "constexpr", "H": "constexpr",
               "C": "constexpr", "B": "constexpr"},
    constexprs={"T": T, "H": H, "C": C, "B": 256},
    args=[Arg("x", IN, "float32", (H, T, C)), Arg("m", IN, "float32", (T * H,), SCRATCHPAD),
          Arg("y", OUT, "float32", (T * H, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-6, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.convert_layout": 2},
               "3-target-specific.mlir": {"vector.transfer_write": 0}},
)
