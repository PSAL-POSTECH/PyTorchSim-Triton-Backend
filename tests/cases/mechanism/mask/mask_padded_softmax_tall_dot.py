"""Online softmax of 4,608 rows in a block of 8,192, 768 keys a step in a block of 1,024: the dot's 36 tiles of rows
are popped in a loop, whose trips store each row's largest score and its sum at a row index computed in the loop."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, K, D = 4608, 1536, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_padded_softmax_tall_dot(q_ptr, k_ptr, v_ptr, y_ptr, M: tl.constexpr, K: tl.constexpr,
                                       D: tl.constexpr, MB: tl.constexpr, STEP: tl.constexpr):
        rows, d = tl.arange(0, MB)[:, None], tl.arange(0, D)
        q = tl.load(q_ptr + rows * D + d[None, :], rows < M, other=0.0)
        most, total = tl.full((MB,), -1.0e30, tl.float32), tl.zeros((MB,), tl.float32)
        acc = tl.zeros((MB, D), tl.float32)
        for start in range(0, K, STEP):
            at = tl.arange(0, 1024)
            n, held = start + at, at < STEP
            k = tl.load(k_ptr + n[None, :] * D + d[:, None], held[None, :], other=0.0)
            s = tl.dot(q, k, out_dtype=tl.float32) * 0.0883883476
            s = tl.where(held[None, :], s, -1.0e30)
            new = tl.maximum(most, tl.max(s, axis=1))
            p = tl.where(held[None, :], tl.exp(s - new[:, None]), 0.0)
            alpha = tl.exp(most - new)
            total = total * alpha + tl.sum(p, axis=1)
            v = tl.load(v_ptr + n[:, None] * D + d[None, :], held[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v, out_dtype=tl.float32)
            most = new
        tl.store(y_ptr + rows * D + d[None, :], acc / total[:, None], rows < M)

    return mask_padded_softmax_tall_dot


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {n: torch.randn(r * D, generator=g).to(torch.bfloat16) for n, r in (("q", M), ("k", K), ("v", K))}


def reference(inputs):
    q, k, v = (inputs[n].reshape(-1, D).float() for n in "qkv")
    return {"y": ((q @ k.T * 0.0883883476).softmax(dim=1) @ v).reshape(-1)}


SPEC = KernelSpec(
    name="mask_padded_softmax_tall_dot", kernel=kernel,
    signature={"q_ptr": "*bf16", "k_ptr": "*bf16", "v_ptr": "*bf16", "y_ptr": "*fp32",
               "M": "constexpr", "K": "constexpr", "D": "constexpr", "MB": "constexpr", "STEP": "constexpr"},
    constexprs={"M": M, "K": K, "D": D, "MB": 8192, "STEP": 768},
    args=[Arg("q", IN, "bfloat16", (M * D,)), Arg("k", IN, "bfloat16", (K * D,)), Arg("v", IN, "bfloat16", (K * D,)),
          Arg("y", OUT, "float32", (M * D,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=2e-2, atol=2e-2,
)
