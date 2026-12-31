"""A dot's product, each of its 4 heads of 128 columns squared and summed, the columns over the lanes: a hand-written kernel
that reads the product takes them so (Arg.readers). Breaks if the sum turns the product for its rows: that moves it all."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, K, H, D = 256, 128, 4, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_product_across_the_lanes_behind_a_view(x_ptr, w_ptr, y_ptr, s_ptr, M: tl.constexpr, K: tl.constexpr,
                                                      H: tl.constexpr, D: tl.constexpr):
        m, k, n = tl.arange(0, M), tl.arange(0, K), tl.arange(0, H * D)
        x = tl.load(x_ptr + m[:, None] * K + k[None, :])
        w = tl.load(w_ptr + k[:, None] * (H * D) + n[None, :])
        y = tl.dot(x, w, out_dtype=tl.float32).to(tl.bfloat16)
        tl.store(y_ptr + m[:, None] * (H * D) + n[None, :], y)
        y = y.to(tl.float32)
        tl.store(s_ptr + m[:, None] * H + tl.arange(0, H)[None, :], tl.sum(tl.reshape(y * y, (M, H, D)), axis=2))

    return reduce_product_across_the_lanes_behind_a_view


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randint(-1, 2, s, generator=g).to(torch.bfloat16) for k, s in (("x", (M, K)), ("w", (K, H * D)))}


def reference(inputs):
    y = inputs["x"].float() @ inputs["w"].float()
    return {"y": y.to(inputs["x"].dtype), "s": y.reshape(M, H, D).pow(2).sum(2)}


SPEC = KernelSpec(
    name="reduce_product_across_the_lanes_behind_a_view", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*bf16", "s_ptr": "*fp32", "M": "constexpr",
               "K": "constexpr", "H": "constexpr", "D": "constexpr"},
    constexprs={"M": M, "K": K, "H": H, "D": D},
    args=[Arg("x", IN, "bfloat16", (M, K), SCRATCHPAD), Arg("w", IN, "bfloat16", (K, H * D), SCRATCHPAD),
          Arg("y", OUT, "bfloat16", (M, H * D), SCRATCHPAD, readers=(
              {"loops": [[M * H, D]], "reduced": [[D, 1]]}, {"loops": [], "reduced": [], "lanes": 1})),
          Arg("s", OUT, "float32", (M, H), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-5, atol=1e-5,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.distributed_reduction": 1, "memref<256x4x128xf32": 0,
                                             "memref<256x512xbf16": 0}},
)
