"""x's two halves of each head put side by side, as Inductor writes a concatenation of views: the second part's index is
the column less the first part's length, under a mask that keeps it at 0 or more. Breaks if that subtraction makes the
part's remainder and quotient a gather by an index an element, or if they are taken of the wrong column."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

R, H, C = 128, 4, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ptr_modulo_of_an_offset_a_mask_keeps_positive(x_ptr, y_ptr, R: tl.constexpr, H: tl.constexpr, C: tl.constexpr):
        r, c = tl.arange(0, R)[:, None], tl.arange(0, 2 * H * C)[None, :]
        a = tl.load(x_ptr + r * 2 * H * C + c // C % H * 2 * C + c % C, mask=c < H * C, other=0.0)
        k = (-H * C) + c
        b = tl.load(x_ptr + C + r * 2 * H * C + k // C % H * 2 * C + k % C, mask=c >= H * C, other=0.0)
        tl.store(y_ptr + r * 2 * H * C + c, tl.where(c < H * C, a, b))

    return ptr_modulo_of_an_offset_a_mask_keeps_positive


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, H, 2 * C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    x = inputs["x"]
    return {"y": x.unflatten(2, (2, C)).transpose(1, 2).reshape(R, 2 * H * C)}


SPEC = KernelSpec(
    name="ptr_modulo_of_an_offset_a_mask_keeps_positive", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "H": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "H": H, "C": C},
    args=[Arg("x", IN, "float32", (R, H, 2 * C)), Arg("y", OUT, "float32", (R, 2 * H * C))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    expect_ir={"2-target-independent.mlir": {"offset_stride": 0}},
)
