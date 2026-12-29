"""An i1 TENSOR as one side of `&`: three masks parseAnd refuses, on the side it cannot read.

An `and` of masks is a box only where both its sides are, so parseAnd fails with the first side that fails, whatever
that side left in `masks`. Loads 1 and 2 are the same expression with the operands swapped; load 3 is a compare.

  Load 1: `mu & (r < n)`. `mu` is an arith.select, which parse() has no arm for: the left side fails.
  Load 2: `(r < n) & mu`. The right side fails.
  Load 3: `mc & (r < n)`. `mc` is `b8 != 0`, a predicate that is no range: parseCmp records it as the axis' own mask
          and fails.

Each load then keeps the whole i1 as its element mask, beside the box of the conjunct that is one, `r < n`.
(mask_gs_from_structured.py is the file where an i1 of rank 1 becomes the mask of one axis: an expand_dims takes it as
it stands.)

torch equivalent: three masked loads, see reference(). Runtime scalar n=20.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

N = 256
BLOCK = 32
NVAL = 20


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_1d_bool_tensor_and_kernel(x_ptr, b_ptr, o_ptr, n,
                                       BLOCK: tl.constexpr):
        r = tl.arange(0, BLOCK)
        mp = x_ptr + r

        b8 = tl.load(b_ptr + r)
        mc = b8 != 0                       # cmpi ne: no range
        mu = tl.where(r < n, mc, b8 > 1)   # arith.select: no arm

        v = tl.load(mp, mask=mu & (r < n), other=0.0)     # 1 lhs fails
        v += tl.load(mp, mask=(r < n) & mu, other=0.0)    # 2 rhs fails
        v += tl.load(mp, mask=mc & (r < n), other=0.0)    # 3 lhs fails
        tl.store(o_ptr + r, v)

    return mask_1d_bool_tensor_and_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(N, generator=g, dtype=torch.float32),
            "b": torch.ones(BLOCK, dtype=torch.int8)}


def reference(inputs):
    import torch
    x, b8 = inputs["x"], inputs["b"]
    r = torch.arange(BLOCK)
    base = x[0:BLOCK]
    z = torch.zeros(BLOCK, dtype=torch.float32)
    mc = b8 != 0
    mu = torch.where(r < NVAL, mc, b8 > 1)
    v = torch.where(mu & (r < NVAL), base, z)
    v = v + torch.where((r < NVAL) & mu, base, z)
    v = v + torch.where(mc & (r < NVAL), base, z)
    return {"o": v}


SPEC = KernelSpec(
    name="mask_1d_bool_tensor_and_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "b_ptr": "*i8", "o_ptr": "*fp32", "n": "i32",
               "BLOCK": "constexpr"},
    constexprs={"BLOCK": BLOCK},
    args=[Arg("x", IN, "float32", (N,)), Arg("b", IN, "int8", (BLOCK,)),
          Arg("o", OUT, "float32", (BLOCK,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    extra={"scalar_values": {"n": NVAL}},
)
