"""A dot whose product one kernel sums along its columns and another, hand-written, reads with them over the lanes
(Arg.readers): it is made as the second takes it. Breaks if the sum lays the product's rows over the lanes."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, K, N = 512, 128, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def layout_dot_for_a_reader_of_one_layout(x_ptr, w_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
        m, k, n = tl.arange(0, M), tl.arange(0, K), tl.arange(0, N)
        x = tl.load(x_ptr + m[:, None] * K + k[None, :])
        w = tl.load(w_ptr + k[:, None] * N + n[None, :])
        tl.store(y_ptr + m[:, None] * N + n[None, :], tl.dot(x, w, out_dtype=tl.float32).to(tl.bfloat16))

    return layout_dot_for_a_reader_of_one_layout


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randint(-1, 2, s, generator=g).to(torch.bfloat16) for k, s in (("x", (M, K)), ("w", (K, N)))}


def reference(inputs):
    return {"y": (inputs["x"].float() @ inputs["w"].float()).to(inputs["x"].dtype)}


SPEC = KernelSpec(
    name="layout_dot_for_a_reader_of_one_layout", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*bf16", "M": "constexpr", "K": "constexpr",
               "N": "constexpr"},
    constexprs={"M": M, "K": K, "N": N},
    args=[Arg("x", IN, "bfloat16", (M, K)), Arg("w", IN, "bfloat16", (K, N)),
          Arg("y", OUT, "bfloat16", (M, N), SCRATCHPAD, readers=(
              {"loops": [[M, N]], "reduced": [[N, 1]]}, {"loops": [], "reduced": [], "lanes": 1}))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
    expect_ir={"2-target-independent.mlir": {"memref<512x256xbf16": 0, "memref<512x256xf32": 0}},
)
