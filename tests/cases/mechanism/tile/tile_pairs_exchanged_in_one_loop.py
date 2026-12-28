"""Pins the step of a sorting network on keys and the numbers they carry: which key is larger is found once and picks
the larger and the smaller pair, two tiles of each type, in one loop. Breaks if a tile stays out of that loop because it
makes one of its type, and the mask is stored for it (expect_ir), or if two tiles share a buffer (values)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N = 256, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_pairs_exchanged_in_one_loop(x_ptr, i_ptr, y_ptr, j_ptr, a_ptr, k_ptr, b_ptr, l_ptr,
                                         M: tl.constexpr, N: tl.constexpr):
        at = tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
        x, i, y, j = tl.load(x_ptr + at), tl.load(i_ptr + at), tl.load(y_ptr + at), tl.load(j_ptr + at)
        above = x > y
        tl.store(a_ptr + at, tl.where(above, x, y))
        tl.store(k_ptr + at, tl.where(above, i, j))
        tl.store(b_ptr + at, tl.where(above, y, x))
        tl.store(l_ptr + at, tl.where(above, j, i))

    return tile_pairs_exchanged_in_one_loop


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    of = lambda first: torch.arange(first, first + M * N, dtype=torch.int32).reshape(M, N)
    return {"x": torch.randn(M, N, generator=g), "i": of(0), "y": torch.randn(M, N, generator=g), "j": of(M * N)}


def reference(inputs):
    import torch
    x, i, y, j = (inputs[n] for n in "xiyj")
    above = x > y
    return {"a": torch.where(above, x, y), "k": torch.where(above, i, j),
            "b": torch.where(above, y, x), "l": torch.where(above, j, i)}


SPEC = KernelSpec(
    name="tile_pairs_exchanged_in_one_loop", kernel=kernel,
    signature={"x_ptr": "*fp32", "i_ptr": "*i32", "y_ptr": "*fp32", "j_ptr": "*i32", "a_ptr": "*fp32", "k_ptr": "*i32",
               "b_ptr": "*fp32", "l_ptr": "*i32", "M": "constexpr", "N": "constexpr"},
    constexprs={"M": M, "N": N},
    args=[Arg("x", IN, "float32", (M, N)), Arg("i", IN, "int32", (M, N)), Arg("y", IN, "float32", (M, N)),
          Arg("j", IN, "int32", (M, N)), Arg("a", OUT, "float32", (M, N)), Arg("k", OUT, "int32", (M, N)),
          Arg("b", OUT, "float32", (M, N)), Arg("l", OUT, "int32", (M, N))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
    # ONE LOOP IS THE CLAIM: the four tiles are read once and the four made of them written, and no mask between.
    expect_ir={"2-target-independent.mlir": {"affine.vector_load": 4, "affine.vector_store": 4, "arith.cmpf": 1}},
)
