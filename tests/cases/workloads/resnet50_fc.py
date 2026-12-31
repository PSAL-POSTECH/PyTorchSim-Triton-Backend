"""ResNet-50's fully connected layer, x @ w.T for one row x, as Inductor writes the sum of products: 512 of its 1000
output features a trip, each the sum of all 2048 products at once. x and w are in the scratchpad (Arg.memory), w's 2048
input features over the lanes, and the sums go to DRAM. Breaks if the 488 features of the last trip are masked at run
time: w's tiles are then copied, element by element, before the products read them."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N, K, BN = 1000, 2048, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def resnet50_fc(x_ptr, w_ptr, o_ptr, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr):
        k = tl.arange(0, K)[None, :]
        for start in tl.range(0, N, BN):
            n = start + tl.arange(0, BN)[:, None]
            live = n < N
            product = tl.load(x_ptr + k).to(tl.float32) * tl.load(w_ptr + k + K * n, live, other=0.0).to(tl.float32)
            tl.store(o_ptr + n, tl.sum(tl.where(live, product, 0), 1)[:, None], live)

    return resnet50_fc


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(K, generator=g).to(torch.bfloat16), "w": torch.randn(N, K, generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"o": (inputs["w"].double().reshape(N, K) @ inputs["x"].double()).float()}


SPEC = KernelSpec(
    name="resnet50_fc", kernel=kernel,
    signature={"x_ptr": "*bf16", "w_ptr": "*bf16", "o_ptr": "*fp32", **{k: "constexpr" for k in ("N", "K", "BN")}},
    constexprs={"N": N, "K": K, "BN": BN},
    args=[Arg("x", IN, "bfloat16", (K,), SCRATCHPAD), Arg("w", IN, "bfloat16", (N, K), SCRATCHPAD),
          Arg("o", OUT, "float32", (N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-3,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 2, "scf.for": 0}},
)
