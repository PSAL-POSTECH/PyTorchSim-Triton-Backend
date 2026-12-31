"""A convolution of 17 taps along the rows of x, 32 columns, int8, x and its weights in the scratchpad (Arg.memory):
a dot a tap, over a quarter of the lanes. Three taps go side by side on the lanes, the last two alone. Breaks if a
tap's lanes read another tap's rows, or if the lanes past the last two taps' 64 are summed."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec


def spec(elt, acc):
    """The KernelSpec for inputs of Triton type `elt` and sums of `acc`."""
    M, K, N, TAPS = 256, 32, 128, 17
    dtype = {"i8": "int8", "fp32": "float32", "i32": "int32"}

    def kernel():
        import triton
        import triton.language as tl

        @triton.jit
        def tap_of(x_ptr, w_ptr, acc, m, k, n, tap: tl.constexpr, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
            """`acc` and the dot of the rows `tap` past `m` - 8, zeros where x has none."""
            at = m + tap - 8
            x = tl.load(x_ptr + at[:, None] * K + k[None, :], mask=((at >= 0) & (at < M))[:, None], other=0)
            return tl.dot(x, tl.load(w_ptr + (tap * K + k[:, None]) * N + n[None, :]), acc)

        @triton.jit
        def tile_gemm_short_k_side_by_side(x_ptr, w_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
                                           TAPS: tl.constexpr):
            m, k, n = tl.arange(0, M), tl.arange(0, K), tl.arange(0, N)
            acc = tl.zeros((M, N), dtype=y_ptr.dtype.element_ty)
            for tap in tl.static_range(TAPS):
                acc = tap_of(x_ptr, w_ptr, acc, m, k, n, tap, M, K, N)
            tl.store(y_ptr + m[:, None] * N + n[None, :], acc)

        return tile_gemm_short_k_side_by_side

    def make_inputs(torch, seed=0):
        g = torch.Generator().manual_seed(seed)
        return {name: torch.randint(-128, 128, shape, generator=g).to(getattr(torch, dtype[elt]))
                for name, shape in (("x", (M, K)), ("w", (TAPS * K, N)))}

    def reference(inputs):
        import torch
        x, w = inputs["x"].double().reshape(M, K), inputs["w"].double().reshape(TAPS, K, N)
        x = torch.cat([torch.zeros(8, K).double(), x, torch.zeros(8, K).double()])
        return {"y": sum(x[t:t + M] @ w[t] for t in range(TAPS)).to(getattr(torch, dtype[acc]))}

    return KernelSpec(
        name="tile_gemm_short_k_side_by_side", kernel=kernel,
        signature={"x_ptr": f"*{elt}", "w_ptr": f"*{elt}", "y_ptr": f"*{acc}",
                   **{k: "constexpr" for k in ("M", "K", "N", "TAPS")}},
        constexprs={"M": M, "K": K, "N": N, "TAPS": TAPS},
        args=[Arg("x", IN, dtype[elt], (M, K), SCRATCHPAD), Arg("w", IN, dtype[elt], (TAPS * K, N), SCRATCHPAD),
              Arg("y", OUT, dtype[acc], (M, N))],
        grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)


SPEC = spec("i8", "i32")
