"""x, 8192 rows of 64 in DRAM, times s, one value a row held as [128, 64] in the scratchpad (Arg.memory): row z reads
s[z % 128][z // 128], so a tile of 4096 rows takes 32 lanes of each of 128 rows of the slot, from lane 32 in the
second trip. Breaks if the turned tile is read from lane 0 there."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

Z, X = 8192, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_turned_off_lane_0(x_ptr, s_ptr, y_ptr, Z: tl.constexpr, X: tl.constexpr,
                                                   B: tl.constexpr):
        c = tl.arange(0, X)[None, :]
        for z0 in range(0, Z, B):
            z = z0 + tl.arange(0, B)[:, None]
            s = tl.load(s_ptr + z % 128 * 64 + z // 128)
            tl.store(y_ptr + z * X + c, tl.load(x_ptr + z * X + c) * s)

    return tile_scratchpad_argument_turned_off_lane_0


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(Z, X, generator=g), "s": torch.randn(128, 64, generator=g)}


def reference(inputs):
    return {"y": inputs["x"].reshape(Z, X) * inputs["s"].reshape(128, 64).t().reshape(Z, 1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_turned_off_lane_0", kernel=kernel,
    signature={"x_ptr": "*fp32", "s_ptr": "*fp32", "y_ptr": "*fp32", "Z": "constexpr", "X": "constexpr",
               "B": "constexpr"},
    constexprs={"Z": Z, "X": X, "B": 4096},
    args=[Arg("x", IN, "float32", (Z, X)), Arg("s", IN, "float32", (128, 64), SCRATCHPAD),
          Arg("y", OUT, "float32", (Z, X))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
