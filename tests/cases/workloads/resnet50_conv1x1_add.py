"""ResNet-50's last 1 x 1 convolution of a layer 3 block, a matmul of its pixels, with the batch norm, the block's
input added and the relu, every tensor in the scratchpad (Arg.memory). Breaks if a tensor is copied to a tile of its
own (a load each of the sums, the statistics and the residual, a store of the zeros and of the answer, no other), or if
the 196 pixels of a tile of 256 are written past."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, K, N, B = 14 * 14, 256, 1024, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def resnet50_conv1x1_add(x_ptr, w_ptr, m_ptr, s_ptr, r_ptr, o_ptr, M: tl.constexpr, K: tl.constexpr,
                             N: tl.constexpr, B: tl.constexpr):
        i, k, n = tl.arange(0, B), tl.arange(0, K), tl.arange(0, N)
        live = (i < M)[:, None]
        acc = tl.dot(tl.load(x_ptr + i[:, None] * K + k[None, :], mask=live, other=0.0),
                     tl.load(w_ptr + k[:, None] * N + n[None, :]))
        m, s = tl.load(m_ptr + n)[None, :].to(tl.float32), tl.load(s_ptr + n)[None, :].to(tl.float32)
        r = tl.load(r_ptr + i[:, None] * N + n[None, :], mask=live, other=0.0).to(tl.float32)
        tl.store(o_ptr + i[:, None] * N + n[None, :], tl.maximum(acc * s + m + r, 0.0).to(tl.bfloat16), mask=live)

    return resnet50_conv1x1_add


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M, K, generator=g).to(torch.bfloat16),
            "w": (torch.randn(K, N, generator=g) / 16).to(torch.bfloat16),
            "m": torch.randn(N, generator=g).to(torch.bfloat16), "s": torch.rand(N, generator=g).to(torch.bfloat16),
            "r": torch.randn(M, N, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    x = {k: v.float() for k, v in inputs.items()}
    y = x["x"].reshape(M, K) @ x["w"].reshape(K, N) * x["s"] + x["m"] + x["r"].reshape(M, N)
    return {"o": torch.relu(y).to(torch.bfloat16)}


SPEC = KernelSpec(
    name="resnet50_conv1x1_add", kernel=kernel,
    signature={**{f"{k}_ptr": "*bf16" for k in "xwmsro"}, **{k: "constexpr" for k in "MKNB"}},
    constexprs={"M": M, "K": K, "N": N, "B": B},
    args=[Arg("x", IN, "bfloat16", (M, K), SCRATCHPAD), Arg("w", IN, "bfloat16", (K, N), SCRATCHPAD),
          Arg("m", IN, "bfloat16", (N,), SCRATCHPAD), Arg("s", IN, "bfloat16", (N,), SCRATCHPAD),
          Arg("r", IN, "bfloat16", (M, N), SCRATCHPAD), Arg("o", OUT, "bfloat16", (M, N), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-2,
    expect_ir={"2-target-independent.mlir": {
        "pytorchsim.transfer": 0, "pytorchsim.convert_layout": 0, "pytorchsim.dot": 0, "pytorchsim.fused_dot": 1}},
)
