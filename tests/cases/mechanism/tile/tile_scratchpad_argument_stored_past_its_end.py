"""Pairs computed a block at a time into the scratchpad, whose last block has half its rows: the store writes nothing
past the tensor's slot."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N, B = 262144 + 131072, 262144


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def scratchpad_argument_stored_past_its_end(x_ptr, y_ptr, N: tl.constexpr, B: tl.constexpr):
        pair = tl.arange(0, 2)[None, :]
        for first in range(0, N, B):
            at = first + tl.arange(0, B)[:, None]
            y = tl.load(x_ptr + tl.broadcast_to(1 + 2 * at, [B, 2]), (pair < 1) & (at < N), other=0.0).to(tl.float32)
            x = tl.load(x_ptr + tl.broadcast_to(2 * at, [B, 2]), (pair >= 1) & (at < N), other=0.0).to(tl.float32)
            tl.store(y_ptr + (pair + 2 * at), tl.where(pair < 1, -y, x).to(tl.bfloat16), at < N)

    return scratchpad_argument_stored_past_its_end


def make_inputs(torch, seed=0):
    return {"x": torch.randn(2 * N, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)}


def reference(inputs):
    x = inputs["x"].reshape(N, 2)
    import torch
    return {"y": torch.stack([-x[:, 1], x[:, 0]], 1).reshape(-1)}


SPEC = KernelSpec(
    name="scratchpad_argument_stored_past_its_end", kernel=kernel,
    signature={"x_ptr": "*bf16", "y_ptr": "*bf16", "N": "constexpr", "B": "constexpr"},
    constexprs={"N": N, "B": B},
    args=[Arg("x", IN, "bfloat16", (2 * N,)),
          Arg("y", OUT, "bfloat16", (2 * N,), "scratchpad", (N // 64, 128), (128, 1))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
