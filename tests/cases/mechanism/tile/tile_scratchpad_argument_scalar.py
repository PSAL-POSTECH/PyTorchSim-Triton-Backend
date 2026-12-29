"""x times one scale in the scratchpad (Arg.memory), read as a scalar, as a one-row quantized matmul's epilogue reads
its scale. Breaks if a scalar read, which has no tile, is refused or reads another lane than the slot's first."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 64, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_scalar(x_ptr, s_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr):
        r, c = tl.arange(0, R)[:, None], tl.arange(0, C)[None, :]
        tl.store(y_ptr + r * C + c, tl.load(x_ptr + r * C + c) * tl.load(s_ptr))

    return tile_scratchpad_argument_scalar


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, C, generator=g), "s": torch.randn(1, generator=g)}


def reference(inputs):
    return {"y": inputs["x"] * inputs["s"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_scalar", kernel=kernel,
    signature={"x_ptr": "*fp32", "s_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (R, C)), Arg("s", IN, "float32", (1,), SCRATCHPAD),
          Arg("y", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
