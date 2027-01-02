"""x, H heads of T rows by C in DRAM, scaled by s, one value a row of a head, H stepping one element, in the scratchpad
(Arg.memory), into DRAM. s fills H lanes and is broadcast over C, which fills them all: the tile has C over the lanes
and s is what moves. Breaks if the layout of s lays the tile, which then uses H lanes."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

T, H, C = 256, 32, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_scales_a_dram_tile(x_ptr, s_ptr, y_ptr, T: tl.constexpr, H: tl.constexpr,
                                                    C: tl.constexpr, B: tl.constexpr):
        h, c = tl.arange(0, H)[:, None, None], tl.arange(0, C)[None, None, :]
        for t0 in range(0, T, B):
            t = t0 + tl.arange(0, B)[None, :, None]
            x = tl.load(x_ptr + h * (T * C) + t * C + c)
            tl.store(y_ptr + h * (T * C) + t * C + c, x * tl.load(s_ptr + t * H + h))

    return tile_scratchpad_argument_scales_a_dram_tile


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H, T, C, generator=g), "s": torch.randn(T, H, generator=g)}


def reference(inputs):
    return {"y": inputs["x"] * inputs["s"].t()[:, :, None]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_scales_a_dram_tile", kernel=kernel,
    signature={"x_ptr": "*fp32", "s_ptr": "*fp32", "y_ptr": "*fp32", "T": "constexpr", "H": "constexpr",
               "C": "constexpr", "B": "constexpr"},
    constexprs={"T": T, "H": H, "C": C, "B": 128},
    args=[Arg("x", IN, "float32", (H, T, C)), Arg("s", IN, "float32", (T, H), SCRATCHPAD),
          Arg("y", OUT, "float32", (H, T, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-6, atol=1e-6,
    expect_ir={"2-target-independent.mlir": {"memref<32x128x128xf32": 0}},
)
