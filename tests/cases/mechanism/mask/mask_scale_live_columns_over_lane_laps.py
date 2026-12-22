"""Scores of 4 query rows against 1024 keys from a dot, scaled by a constant, the keys past a runtime length set to a
fill: the dot leaves the keys on the 128 lanes eight laps deep, each lap holding the four rows.

WHAT IT PINS. The key index the mask reads comes from the position in one vector over a lane's eight laps of the
four rows (the lap is the position over 4, the key that lap times 128 plus the lane): one load, multiply, compare,
select and store of 32 elements, no loop over the laps; every score is unchanged.

WHAT WOULD BREAK IT. A loop of eight trips over the laps, each loading the four rows of one lap and building its
mask again; or a lap or lane read from the wrong digit of the position, which moves the fill to other keys.

torch equivalent: torch.where(arange(K) < n, (q @ k.T) * 0.25, -1e30).
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, K, D, N_LIVE = 4, 1024, 128, 777


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_scale_live_columns_over_lane_laps_kernel(q_ptr, k_ptr, o_ptr, n, R: tl.constexpr, K: tl.constexpr,
                                                      D: tl.constexpr):
        rr, rk, rd = tl.arange(0, R), tl.arange(0, K), tl.arange(0, D)
        q = tl.load(q_ptr + rr[:, None] * D + rd[None, :])
        k = tl.load(k_ptr + rk[:, None] * D + rd[None, :])
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * 0.25
        tl.store(o_ptr + rr[:, None] * K + rk[None, :], tl.where(rk[None, :] < n, s, -1e30))

    return mask_scale_live_columns_over_lane_laps_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"q": torch.randn(R, D, generator=g).to(torch.bfloat16),
            "k": torch.randn(K, D, generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    s = (inputs["q"].float() @ inputs["k"].float().T) * 0.25
    return {"o": torch.where(torch.arange(K)[None, :] < N_LIVE, s, torch.full_like(s, -1e30))}


SPEC = KernelSpec(
    name="mask_scale_live_columns_over_lane_laps_kernel", kernel=kernel,
    signature={"q_ptr": "*bf16", "k_ptr": "*bf16", "o_ptr": "*fp32", "n": "i32", "R": "constexpr", "K": "constexpr",
               "D": "constexpr"},
    constexprs={"R": R, "K": K, "D": D},
    args=[Arg("q", IN, "bfloat16", (R, D)), Arg("k", IN, "bfloat16", (K, D)), Arg("o", OUT, "float32", (R, K))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-3, atol=1e-3,
    extra={"scalar_args": [("n", "int32_t")], "scalar_values": {"n": N_LIVE}},
    expect_ir={"08-transformed.mlir": {"arith.divui": 1}},
)
