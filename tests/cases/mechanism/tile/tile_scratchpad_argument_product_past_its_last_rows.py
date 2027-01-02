"""The product of x, 12288 rows of 128, and w stored in y, in the scratchpad's last slot (Arg.memory), by tiles of 8192
bfloat16 rows. Breaks if the dot writes the last tile whole in place: the timing run has no memory past the slot."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, K, N, B = 12288, 128, 128, 8192


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_product_past_its_last_rows(x_ptr, w_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr,
                                                            N: tl.constexpr, B: tl.constexpr):
        k, n = tl.arange(0, K), tl.arange(0, N)
        w = tl.load(w_ptr + k[:, None] * N + n[None, :])
        for first in range(0, M, B):
            m = first + tl.arange(0, B)
            x = tl.load(x_ptr + m[:, None] * K + k[None, :], mask=m[:, None] < M, other=0.0)
            y = tl.dot(x, w, out_dtype=tl.float32)
            tl.store(y_ptr + m[:, None] * N + n[None, :], y.to(tl.bfloat16), mask=m[:, None] < M)

    return tile_scratchpad_argument_product_past_its_last_rows


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(*s, generator=g).to(torch.bfloat16) for k, s in (("x", (M, K)), ("w", (K, N)))}


def reference(inputs):
    return {"y": (inputs["x"].float() @ inputs["w"].float()).to(inputs["x"].dtype)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_product_past_its_last_rows", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*bf16", "M": "constexpr", "K": "constexpr",
               "N": "constexpr", "B": "constexpr"},
    constexprs={"M": M, "K": K, "N": N, "B": B},
    args=[Arg("x", IN, "bfloat16", (M, K)), Arg("w", IN, "bfloat16", (K, N)),
          Arg("y", OUT, "bfloat16", (M, N), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-2, atol=1e-2,
)
