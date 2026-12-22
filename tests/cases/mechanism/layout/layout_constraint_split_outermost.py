"""A head's K and V loaded as one [N, 2, D] tile (one DMA per token row), split in the scratchpad and fed to the two
decode dots: s = q @ k.T and o = p @ v.

WHAT IT PINS. lane_layout((1, 0, 2)) keeps the permuted [N, D, 2] tile with its lanes on D and the split digit
each lane's outermost, so each half is a run of N elements per lane; the dots take the halves as rank-reducing
subviews of that buffer (bank_layout's _is_one_run_per_lane drops the split dim).

WHAT WOULD BREAK IT. an order with the split dim second, (1, 2, 0), puts the split digit innermost (each half strided by 2); a subview
that drops a unit dim refused as "not a run at one step".

torch equivalent: kv.view(N, 2, D) -> k, v = kv[:, 0], kv[:, 1]; q @ k.t() and p @ v.
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, D = 8, 256, 128


def kernel():
    import triton
    import triton.language as tl
    from triton.language.extra import pytorchsim

    @triton.jit
    def layout_constraint_split_outermost_kernel(q_ptr, kv_ptr, p_ptr, s_ptr, o_ptr, M: tl.constexpr,
                                                 N: tl.constexpr, D: tl.constexpr):
        rm, rn, rd = tl.arange(0, M), tl.arange(0, N), tl.arange(0, D)
        kv = tl.reshape(tl.load(kv_ptr + rn[:, None] * (2 * D) + tl.arange(0, 2 * D)[None, :]), (N, 2, D))
        k, v = tl.split(pytorchsim.layout_constraint(tl.permute(kv, (0, 2, 1)), pytorchsim.lane_layout((1, 0, 2))))
        q = tl.load(q_ptr + rm[:, None] * D + rd[None, :])
        tl.store(s_ptr + rm[:, None] * N + rn[None, :], tl.dot(q, tl.trans(k), out_dtype=tl.float32))
        p = tl.load(p_ptr + rm[:, None] * N + rn[None, :])
        tl.store(o_ptr + rm[:, None] * D + rd[None, :], tl.dot(p, v, out_dtype=tl.float32))

    return layout_constraint_split_outermost_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"q": torch.randn(M, D, generator=g).to(torch.bfloat16),
            "kv": torch.randn(N, 2 * D, generator=g).to(torch.bfloat16),
            "p": torch.rand(M, N, generator=g).to(torch.bfloat16)}


def reference(inputs):
    kv = inputs["kv"].float().view(N, 2, D)
    return {"s": inputs["q"].float() @ kv[:, 0].t(), "o": inputs["p"].float() @ kv[:, 1]}


SPEC = KernelSpec(
    name="layout_constraint_split_outermost_kernel", kernel=kernel,
    signature={"q_ptr": "*bf16", "kv_ptr": "*bf16", "p_ptr": "*bf16", "s_ptr": "*fp32", "o_ptr": "*fp32",
               "M": "constexpr", "N": "constexpr", "D": "constexpr"},
    constexprs={"M": M, "N": N, "D": D},
    args=[Arg("q", IN, "bfloat16", (M, D)), Arg("kv", IN, "bfloat16", (N, 2 * D)),
          Arg("p", IN, "bfloat16", (M, N)), Arg("s", OUT, "float32", (M, N)), Arg("o", OUT, "float32", (M, D))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-3, atol=1e-3,
    expect="pass",
)
