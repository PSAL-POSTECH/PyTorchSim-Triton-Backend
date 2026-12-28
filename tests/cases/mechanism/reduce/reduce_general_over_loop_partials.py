"""A general-combiner reduce whose inputs come out of an `scf.for`: the split reduction Inductor emits when a row does
not fit one tile, as in ViT's LayerNorm fused with its patch convolution. A loop folds the row into R partial columns
and a second reduction combines those, here with flash attention's (max, sum) pair, so that one is the general path:
seeded from slice 0 along the reduced axis, the rest folded in (reduce_general_combiner.py has the body alone).

The seed slices are copied out of what the loop leaves, `accm` and `accl`, each in the buffer of the tile the loop
carries. Breaks it: the other carried tile's buffer, which has the same type. R stays above 1: at R == 1 the slices
are yielded with no reduce and the copy never appears.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, R = 128, 64, 16


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _online_softmax(m1, l1, m2, l2):
        m = tl.maximum(m1, m2)
        l = l1 * tl.exp(m1 - m) + l2 * tl.exp(m2 - m)
        return m, l

    @triton.jit
    def reduce_general_over_loop_partials_kernel(
            x_ptr, m_ptr, l_ptr, M: tl.constexpr, N: tl.constexpr,
            R: tl.constexpr):
        rm = tl.arange(0, M)
        rr = tl.arange(0, R)
        accm = tl.full((M, R), -1e30, tl.float32)
        accl = tl.zeros((M, R), dtype=tl.float32)
        # THE LOOP. Both accumulators cross the back edge, so the tile the
        # reduction below slices is an scf.for result.
        for k in range(0, N, R):
            x = tl.load(x_ptr + rm[:, None] * N + (k + rr)[None, :])
            newm = tl.maximum(accm, x)
            accl = accl * tl.exp(accm - newm) + tl.exp(x - newm)
            accm = newm
        m, l = tl.reduce((accm, accl), 1, _online_softmax)
        tl.store(m_ptr + rm, m)
        tl.store(l_ptr + rm, l)

    return reduce_general_over_loop_partials_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(M, N, generator=g, dtype=torch.float32)}


def reference(inputs):
    # Folding this pair over a whole row, however it is partitioned, IS the row
    # max and the stable softmax denominator.
    import torch
    x = inputs["x"]
    m = x.amax(dim=1)
    return {"m": m, "l": torch.exp(x - m[:, None]).sum(dim=1)}


SPEC = KernelSpec(
    name="reduce_general_over_loop_partials_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "m_ptr": "*fp32", "l_ptr": "*fp32",
               "M": "constexpr", "N": "constexpr", "R": "constexpr"},
    constexprs={"M": M, "N": N, "R": R},
    args=[Arg("x", IN, "float32", (M, N)),
          Arg("m", OUT, "float32", (M,)),
          Arg("l", OUT, "float32", (M,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
    rtol=1e-4, atol=1e-4,
)
