"""x, 1024 rows of 8 heads of 64 in DRAM, times s, one value a row and head in the scratchpad (Arg.memory), 256 rows at
a time. Breaks if a block's first row, known at run time, is not found in the slot, whose rows are over the lanes."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

T, H, F = 1024, 8, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_short_rows_in_blocks(x_ptr, s_ptr, y_ptr, T: tl.constexpr, H: tl.constexpr,
                                                      F: tl.constexpr, B: tl.constexpr):
        h, f = tl.arange(0, H)[None, :, None], tl.arange(0, F)[None, None, :]
        for t0 in range(0, T, B):
            row = (t0 + tl.arange(0, B)[:, None, None]) * H + h
            tl.store(y_ptr + row * F + f, tl.load(x_ptr + row * F + f) * tl.load(s_ptr + row))

    return tile_scratchpad_argument_short_rows_in_blocks


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(T, H, F, generator=g), "s": torch.randn(T, H, generator=g)}


def reference(inputs):
    return {"y": inputs["x"].reshape(T, H, F) * inputs["s"].reshape(T, H, 1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_short_rows_in_blocks", kernel=kernel,
    signature={"x_ptr": "*fp32", "s_ptr": "*fp32", "y_ptr": "*fp32", "T": "constexpr", "H": "constexpr",
               "F": "constexpr", "B": "constexpr"},
    constexprs={"T": T, "H": H, "F": F, "B": 256},
    args=[Arg("x", IN, "float32", (T, H, F)), Arg("s", IN, "float32", (T, H), SCRATCHPAD),
          Arg("y", OUT, "float32", (T, H, F))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
