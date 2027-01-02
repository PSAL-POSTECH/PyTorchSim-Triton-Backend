"""A row's exp summed and kept for a dot, over 384 columns in a block of 512: the sum and the tile come out of one
reduce, which reads its columns under the mask, so every tile is cut to 384."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, C, CB, D = 256, 384, 512, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_padded_softmax_kept_and_summed(x_ptr, v_ptr, y_ptr, M: tl.constexpr, C: tl.constexpr, CB: tl.constexpr,
                                            D: tl.constexpr):
        rows, cols, d = tl.arange(0, M)[:, None], tl.arange(0, CB), tl.arange(0, D)[None, :]
        held = cols < C
        x = tl.load(x_ptr + rows * C + cols[None, :], held[None, :], other=0.0)
        v = tl.load(v_ptr + cols[:, None] * D + d, held[:, None], other=0.0)
        s = tl.where(held[None, :], x, -1.0e30)
        p = tl.exp(s - tl.max(s, axis=1)[:, None])
        total = tl.sum(p, axis=1)
        y = tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32) / total[:, None]
        tl.store(y_ptr + rows * D + d, y)

    return mask_padded_softmax_kept_and_summed


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M * C, generator=g), "v": torch.randn(C * D, generator=g).to(torch.bfloat16)}


def reference(inputs):
    p = inputs["x"].reshape(M, C).softmax(dim=1)
    return {"y": (p @ inputs["v"].reshape(C, D).float()).reshape(-1)}


SPEC = KernelSpec(
    name="mask_padded_softmax_kept_and_summed", kernel=kernel,
    signature={"x_ptr": "*fp32", "v_ptr": "*bf16", "y_ptr": "*fp32",
               "M": "constexpr", "C": "constexpr", "CB": "constexpr", "D": "constexpr"},
    constexprs={"M": M, "C": C, "CB": CB, "D": D},
    args=[Arg("x", IN, "float32", (M * C,)), Arg("v", IN, "bfloat16", (C * D,)), Arg("y", OUT, "float32", (M * D,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-2, atol=1e-2, expect_ir={"2-target-independent.mlir": {"x512x": 0}},
)
