"""x[:M] @ w + z @ v, each operand of two lane rounds: x has 192 rows a round in the scratchpad (Arg.memory), z the
tile's 64 in the kernel's own buffer. The two dots are one stream. Breaks if it reads one's rounds as far apart as the
other's."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec


def spec(N, W):
    """The KernelSpec for `N` columns and a w of `W` rows."""
    R, M, K = 192, 64, 256

    def kernel():
        import triton
        import triton.language as tl

        @triton.jit
        def tile_gemm_scratchpad_chain_rounds_apart(x_ptr, w_ptr, z_ptr, v_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr,
                                                    N: tl.constexpr):
            m, k, n = tl.arange(0, M), tl.arange(0, K), tl.arange(0, N)
            x, z = tl.load(x_ptr + m[:, None] * K + k[None, :]), tl.load(z_ptr + m[:, None] * K + k[None, :])
            w, v = tl.load(w_ptr + k[:, None] * N + n[None, :]), tl.load(v_ptr + k[:, None] * N + n[None, :])
            tl.store(y_ptr + m[:, None] * N + n[None, :], tl.dot(z, v, tl.dot(x, w)))

        return tile_gemm_scratchpad_chain_rounds_apart

    def make_inputs(torch, seed=0):
        g = torch.Generator().manual_seed(seed)
        return {name: torch.randn(*shape, generator=g).to(torch.bfloat16)
                for name, shape in (("x", (R, K)), ("w", (W, N)), ("z", (M, K)), ("v", (K, N)))}

    def reference(inputs):
        x, w, z, v = (inputs[name].float().reshape(-1, columns) for name, columns in zip("xwzv", (K, N, K, N)))
        return {"y": x[:M] @ w[:K] + z @ v}

    return KernelSpec(
        name="tile_gemm_scratchpad_chain_rounds_apart", kernel=kernel,
        signature={**{f"{p}_ptr": "*bf16" for p in "xwzv"}, "y_ptr": "*fp32", **{k: "constexpr" for k in "MKN"}},
        constexprs={"M": M, "K": K, "N": N},
        args=[Arg("x", IN, "bfloat16", (R, K), SCRATCHPAD), Arg("w", IN, "bfloat16", (W, N), SCRATCHPAD),
              Arg("z", IN, "bfloat16", (M, K)), Arg("v", IN, "bfloat16", (K, N)), Arg("y", OUT, "float32", (M, N))],
        grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3)


SPEC = spec(N=128, W=256)
