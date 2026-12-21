"""Two tiles of 4 rows of 64 that share nothing, each an exp over a divisor narrowed to bf16 and stored: the
lowering gives each exp a loop of one trip that also packs its result, and each store is a DMA of its own tile.

WHAT IT PINS. The loops of one trip with a pack in them are opened, and the second exp's push goes ahead of the first
store's DMA and of the first exp's pop, so the EUP's latency is waited once (an attention kernel's last step, one
such tail per head); each result is unchanged.

WHAT WOULD BREAK IT. A loop kept closed because it packs; a store DMA held as a barrier nothing moves across; or a
pop moved ahead of another pop or of its own push, which would hand it the other exp's result.

torch equivalent: (x.exp() / d).bfloat16(), (y.exp() / d).bfloat16().
"""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, C = 4, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ops_two_exps_packed_stores_kernel(x_ptr, y_ptr, d_ptr, ox_ptr, oy_ptr, R: tl.constexpr, C: tl.constexpr):
        rr, rc = tl.arange(0, R), tl.arange(0, C)
        at = rr[:, None] * C + rc[None, :]
        x = tl.load(x_ptr + at)
        y = tl.load(y_ptr + at)
        d = tl.load(d_ptr + at)
        tl.store(ox_ptr + at, (tl.exp(x) / d).to(tl.bfloat16))
        tl.store(oy_ptr + at, (tl.exp(y) / d).to(tl.bfloat16))

    return ops_two_exps_packed_stores_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, C, generator=g), "y": torch.randn(R, C, generator=g),
            "d": torch.rand(R, C, generator=g) + 1.0}


def reference(inputs):
    import torch
    d = inputs["d"]
    return {"ox": (inputs["x"].exp() / d).to(torch.bfloat16), "oy": (inputs["y"].exp() / d).to(torch.bfloat16)}


SPEC = KernelSpec(
    name="ops_two_exps_packed_stores_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "d_ptr": "*fp32", "ox_ptr": "*bf16", "oy_ptr": "*bf16",
               "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (R, C)), Arg("y", IN, "float32", (R, C)), Arg("d", IN, "float32", (R, C)),
          Arg("ox", OUT, "bfloat16", (R, C)), Arg("oy", OUT, "bfloat16", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-2, atol=1e-2,
)
