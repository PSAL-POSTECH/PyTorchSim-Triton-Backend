"""Two columns of a convolution over the first 8 of the 12 pixels of a line of x, held in the scratchpad (Arg.memory), a
zero row left of each line, N four pairs of lane tiles: an input is made of two reads, a line each. Breaks if what is
read back for a later N pair is not what the first one made, or is another input's."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

H, L, W, K, N = 8, 12, 8, 128, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_gemm_scratchpad_padded_lines(x_ptr, w_ptr, v_ptr, y_ptr, H: tl.constexpr, L: tl.constexpr, W: tl.constexpr,
                                          K: tl.constexpr, N: tl.constexpr):
        h, c, k, n = tl.arange(0, H)[:, None, None], tl.arange(0, W)[None, :, None], tl.arange(0, K), tl.arange(0, N)
        at = x_ptr + (h * L + c) * K + k[None, None, :]
        left, mid = tl.load(at - K, mask=c >= 1, other=0.0).reshape(H * W, K), tl.load(at).reshape(H * W, K)
        w, v = tl.load(w_ptr + k[:, None] * N + n[None, :]), tl.load(v_ptr + k[:, None] * N + n[None, :])
        tl.store(y_ptr + tl.arange(0, H * W)[:, None] * N + n[None, :], tl.dot(mid, v, tl.dot(left, w)))

    return tile_gemm_scratchpad_padded_lines


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {name: torch.randint(-8, 9, shape, generator=g).to(torch.bfloat16)
            for name, shape in (("x", (H * L, K)), ("w", (K, N)), ("v", (K, N)))}


def reference(inputs):
    import torch
    x, w, v = (inputs[name].float() for name in "xwv")
    x = torch.nn.functional.pad(x.reshape(H, L, K), (0, 0, 1, 0))
    return {"y": x[:, :W].reshape(H * W, K) @ w.reshape(K, N) + x[:, 1:W + 1].reshape(H * W, K) @ v.reshape(K, N)}


SPEC = KernelSpec(
    name="tile_gemm_scratchpad_padded_lines", kernel=kernel,
    signature={**{f"{p}_ptr": "*bf16" for p in "xwv"}, "y_ptr": "*fp32", **{k: "constexpr" for k in "HLWKN"}},
    constexprs={"H": H, "L": L, "W": W, "K": K, "N": N},
    args=[Arg("x", IN, "bfloat16", (H * L, K), SCRATCHPAD), Arg("w", IN, "bfloat16", (K, N), SCRATCHPAD),
          Arg("v", IN, "bfloat16", (K, N), SCRATCHPAD), Arg("y", OUT, "float32", (H * W, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.padded_view": 2}},
)
