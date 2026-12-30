"""One chip's rows through a mixture of experts' gate and up projections, as vLLM TPU runs them: tokamax's gmm_v2, whose
Triton port is the kernel validation/pytorchsim/moe_* times. Rows sorted by expert are multiplied by their expert's fp8
weight, a step at a time, each K block of 512 columns quantized to fp8 where it is used.

Three experts of 3, 140 and 20 rows from row 5 on: steps of one and of two 128-row buckets, that start off an 8-row
boundary, and rows of other chips and other steps in the tiles, which no step may write.

torch equivalent, for the rows of expert e: y = sum_k (fp8(x_k / c_k) @ w[e, k]) * s[e, k] * c_k, c_k = max |x_k| / 448;
o = silu(min(y_gate, 10)) * clamp(y_up, -10, 10)."""
import importlib.util
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec  # noqa: E402

TRITON_PATH = os.path.join(REPO, "validation", "pytorchsim", "moe_gmm2_gate_up_v4_decode_64", "00__gmm_v2_kernel",
                           "_gmm_v2_kernel_triton.py")
ROWS, OFFSET = (3, 140, 20), 5
E, M, K, N, QB = len(ROWS), OFFSET + sum(ROWS), 1024, 512, 512
STARTS = (5, 8, 148, 168)


def kernel():
    spec = importlib.util.spec_from_file_location("_gmm_v2_kernel_triton", TRITON_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._gmm_v2_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(M, K, generator=g).to(torch.bfloat16),
            "w": (torch.randn(E, K, 2 * N, generator=g) * 64).to(torch.float8_e4m3fn),
            "s": (torch.rand(E, K // QB, 2 * N, generator=g) + 0.5) * 0.1 / 64,
            "group": torch.tensor((0, 1, 2, 0, 0, 0), dtype=torch.int32),
            "m": torch.tensor(STARTS + STARTS[-1:] * 3, dtype=torch.int32), "n": torch.tensor([E], dtype=torch.int32)}


def reference(inputs):
    import torch
    a, w = inputs["a"].reshape(M, K).float(), inputs["w"].reshape(E, K, 2 * N).float()
    s, out = inputs["s"].reshape(E, K // QB, 2 * N), torch.zeros(M, N)
    for e in range(E):
        rows, y = slice(STARTS[e], STARTS[e + 1]), 0.0
        for k in range(K // QB):
            x = a[rows, k * QB:(k + 1) * QB]
            c = (x.abs().amax(1, keepdim=True) / 448).to(torch.bfloat16)
            q = (x * (1 / c.float()).to(torch.bfloat16).float()).to(torch.bfloat16).to(torch.float8_e4m3fn).float()
            y = y + q @ w[e, k * QB:(k + 1) * QB] * s[e, k] * c.float()
        gate, up = y[:, :N].clamp(max=10.0), y[:, N:].clamp(-10.0, 10.0)
        out[rows] = gate * torch.sigmoid(gate) * up
    return {"o": out.to(torch.bfloat16)}


CONSTEXPRS = {"K": K, "N": N, "QB": QB, "TM": 256, "BUCKETS": 3, "BN": N, "ACT": 2}
SPEC = KernelSpec(
    name="_gmm_v2_kernel", kernel=kernel,
    signature=dict(a_ptr="*bf16", w_ptr="*fp8e4nv", s_ptr="*fp32", group_ptr="*i32", m_ptr="*i32", n_ptr="*i32", o_ptr="*bf16",
                   **{n: "constexpr" for n in CONSTEXPRS}),
    constexprs=CONSTEXPRS,
    args=[Arg("a", IN, "bfloat16", (M, K)), Arg("w", IN, "float8_e4m3fn", (E, K, 2 * N)),
          Arg("s", IN, "float32", (E, K // QB, 2 * N)), Arg("group", IN, "int32", (E + 3,)),
          Arg("m", IN, "int32", (E + 4,)), Arg("n", IN, "int32", (1,)), Arg("o", OUT, "bfloat16", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, expect="pass",
    rtol=0.0, atol=0.5)     # a step of bf16 at the largest outputs, 64 to 128
