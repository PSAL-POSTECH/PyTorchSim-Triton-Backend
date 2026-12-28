"""The largest |a @ b - c| of each row: a dot whose epilogue stores no element of it, only what each row folds to, and
reads another tile beside it. The pops then have no elementwise output buffer to compare that tile's with.

torch equivalent: (a @ b - c).abs().amax(1)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

P, D = 2, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mixed_dot_minus_tile_reduce_axis1_kernel(a_ptr, b_ptr, c_ptr, o_ptr, D: tl.constexpr):
        pid, i = tl.program_id(0), tl.arange(0, D)
        at = pid * D * D + i[:, None] * D + i[None, :]
        product = tl.dot(tl.load(a_ptr + at), tl.load(b_ptr + at), out_dtype=tl.float32)
        tl.store(o_ptr + pid * D + i, tl.max(tl.abs(product - tl.load(c_ptr + at)), axis=1))

    return mixed_dot_minus_tile_reduce_axis1_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn(P * D * D, generator=g).to(torch.bfloat16),
            "b": torch.randn(P * D * D, generator=g).to(torch.bfloat16),
            "c": torch.randn(P * D * D, generator=g)}


def reference(inputs):
    a, b, c = (inputs[k].float().reshape(P, D, D) for k in "abc")
    return {"o": (a @ b - c).abs().amax(2).reshape(-1)}


SPEC = KernelSpec(
    name="mixed_dot_minus_tile_reduce_axis1_kernel",
    kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "c_ptr": "*fp32", "o_ptr": "*fp32", "D": "constexpr"},
    constexprs={"D": D},
    args=[
        Arg("a", IN, "bfloat16", (P * D * D,)),
        Arg("b", IN, "bfloat16", (P * D * D,)),
        Arg("c", IN, "float32", (P * D * D,)),
        Arg("o", OUT, "float32", (P * D,)),
    ],
    grid=(P,),
    reference=reference,
    make_inputs=make_inputs,
    rtol=1e-4, atol=1e-4,
)
