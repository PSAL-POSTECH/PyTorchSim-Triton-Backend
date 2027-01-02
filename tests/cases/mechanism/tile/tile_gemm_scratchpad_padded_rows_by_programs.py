"""A convolution of nine taps along the rows of four images, one a program, held in the scratchpad one after another
(Arg.memory): a dot a tap, two of them side by side on the lanes, a zero row where the image has none. The tile is six
rows longer than an image, and nothing reads those. The images' layout is stated, K over the lanes: unsaid, M would
be, which takes less room. Breaks if a zero row is read from the image beside a program's, if a program reads the rows
of another, or if the last one's six rows are read past the slot."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

IMAGES, M, BM, K, N, TAPS = 4, 250, 256, 64, 128, 9


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_scratchpad_padded_rows_by_programs(x_ptr, w_ptr, y_ptr, M: tl.constexpr, BM: tl.constexpr,
                                                     K: tl.constexpr, N: tl.constexpr, TAPS: tl.constexpr):
        image = tl.program_id(0)
        m, k, n = tl.arange(0, BM), tl.arange(0, K), tl.arange(0, N)
        acc = tl.zeros((BM, N), dtype=tl.float32)
        for tap in tl.static_range(TAPS):
            at = m + tap - TAPS // 2
            x = tl.load(x_ptr + image * M * K + at[:, None] * K + k[None, :], mask=((at >= 0) & (at < M))[:, None],
                        other=0.0)
            acc = tl.dot(x, tl.load(w_ptr + (tap * K + k[:, None]) * N + n[None, :]), acc)
        tl.store(y_ptr + (image * M + m[:, None]) * N + n[None, :], acc, mask=m[:, None] < M)

    return tile_gemm_scratchpad_padded_rows_by_programs


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {name: torch.randint(-8, 9, shape, generator=g).to(torch.bfloat16)
            for name, shape in (("x", (IMAGES * M, K)), ("w", (TAPS * K, N)))}


def reference(inputs):
    import torch
    x, w = inputs["x"].float().reshape(IMAGES, M, K), inputs["w"].float().reshape(TAPS, K, N)
    x = torch.nn.functional.pad(x, (0, 0, TAPS // 2, TAPS // 2))
    return {"y": sum(x[:, t:t + M] @ w[t] for t in range(TAPS))}


SPEC = KernelSpec(
    name="tile_gemm_scratchpad_padded_rows_by_programs", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "y_ptr": "*fp32",
               **{k: "constexpr" for k in ("M", "BM", "K", "N", "TAPS")}},
    constexprs={"M": M, "BM": BM, "K": K, "N": N, "TAPS": TAPS},
    args=[Arg("x", IN, "bfloat16", (IMAGES * M, K), SCRATCHPAD, assigned=True),
          Arg("w", IN, "bfloat16", (TAPS * K, N), SCRATCHPAD), Arg("y", OUT, "float32", (IMAGES * M, N))],
    grid=(IMAGES,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.padded_view": TAPS}},
)
