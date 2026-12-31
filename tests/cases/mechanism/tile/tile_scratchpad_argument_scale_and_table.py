"""x, 256 tokens of 32 heads of 128, scaled by a value a head, s, and a table t of 128, as a norm and a rotary embedding
scale the queries; x and s are scratchpad tensors (Arg.sizes), and every lane reads all of s over the cross-lane unit.
Breaks if what is read ahead of the loop over the rows is lost, or the loop is written out row by row."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

T, H, C = 256, 32, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_scale_and_table(x_ptr, s_ptr, t_ptr, y_ptr, T: tl.constexpr, H: tl.constexpr,
                                                 C: tl.constexpr):
        r, h = tl.arange(0, T)[:, None, None], tl.arange(0, H)[None, :, None]
        c = tl.arange(0, C)[None, None, :]
        at = r * H * C + h * C + c
        tl.store(y_ptr + at, tl.load(x_ptr + at) * tl.load(s_ptr + r * H + h) * tl.load(t_ptr + c))

    return tile_scratchpad_argument_scale_and_table


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(T * H * C, generator=g), "s": torch.randn(T * H, generator=g),
            "t": torch.randn(C, generator=g)}


def reference(inputs):
    x, s, t = inputs["x"].reshape(T, H, C), inputs["s"].reshape(T, H, 1), inputs["t"]
    return {"y": (x * s * t).reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_scale_and_table", kernel=kernel,
    signature={"x_ptr": "*fp32", "s_ptr": "*fp32", "t_ptr": "*fp32", "y_ptr": "*fp32", "T": "constexpr",
               "H": "constexpr", "C": "constexpr"},
    constexprs={"T": T, "H": H, "C": C},
    args=[Arg("x", IN, "float32", (T * H * C,), SCRATCHPAD, sizes=(T * H, C), strides=(C, 1)),
          Arg("s", IN, "float32", (T * H,), SCRATCHPAD, sizes=(1, T, H, 1), strides=(T * H, H, 1, T * H)),
          Arg("t", IN, "float32", (C,)),
          Arg("y", OUT, "float32", (T * H * C,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-6, atol=0,
    expect_ir={"3-target-specific.mlir": {"affine.for": 0}},
)
