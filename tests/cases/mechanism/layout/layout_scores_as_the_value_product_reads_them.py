"""Online softmax of 4,096 rows, 1,024 keys a step, of tensors the graph has in the scratchpad, features
over the lanes.

WHAT IT PINS. The scores' only dot reader, the value product, takes its left side with the keys over the lanes, so the
scores lie that way (PyTorchSimAnchorLayouts.cpp, WholeMatrix::rowsForDot): a row's largest and its sum cross the lanes,
an eighth of the scores each, and nothing between the two dots is transposed, as in v6e's attention body.

torch equivalent: softmax(q @ k.T) @ v
"""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

M, K, D, STEP = 4096, 2048, 64, 1024


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def layout_scores_as_the_value_product_reads_them(q_ptr, k_ptr, v_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr,
                                                      D: tl.constexpr, STEP: tl.constexpr):
        rows, d = tl.arange(0, M)[:, None], tl.arange(0, D)
        q = tl.load(q_ptr + rows * D + d[None, :])
        most, total = tl.full((M,), -1.0e30, tl.float32), tl.zeros((M,), tl.float32)
        acc = tl.zeros((M, D), tl.float32)
        for start in range(0, K, STEP):
            n = start + tl.arange(0, STEP)
            s = tl.dot(q, tl.load(k_ptr + n[None, :] * D + d[:, None]), out_dtype=tl.float32) * 0.125
            new = tl.maximum(most, tl.max(s, axis=1))
            p = tl.exp(s - new[:, None])
            alpha = tl.exp(most - new)
            total = total * alpha + tl.sum(p, axis=1)
            v = tl.load(v_ptr + n[:, None] * D + d[None, :])
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
            most = new
        tl.store(y_ptr + rows * D + d[None, :], (acc / total[:, None]).to(tl.bfloat16))

    return layout_scores_as_the_value_product_reads_them


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {n: torch.randn(r * D, generator=g).to(torch.bfloat16) for n, r in (("q", M), ("k", K), ("v", K))}


def reference(inputs):
    q, k, v = (inputs[n].reshape(-1, D).float() for n in "qkv")
    return {"y": ((q @ k.T * 0.125).softmax(dim=1) @ v).reshape(-1)}


SPEC = KernelSpec(
    name="layout_scores_as_the_value_product_reads_them", kernel=kernel,
    signature={**dict.fromkeys(("q_ptr", "k_ptr", "v_ptr", "y_ptr"), "*bf16"),
               **dict.fromkeys(("M", "K", "D", "STEP"), "constexpr")},
    constexprs={"M": M, "K": K, "D": D, "STEP": STEP},
    args=[Arg(n, role, "bfloat16", (r, D), SCRATCHPAD, readers=({"loops": [], "reduced": [], "lanes": 1},))
          for n, role, r in (("q", IN, M), ("k", IN, K), ("v", IN, K), ("y", OUT, M))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-2,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.convert_layout": 4}},
)
