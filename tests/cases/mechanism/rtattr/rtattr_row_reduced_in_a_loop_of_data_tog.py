"""Pins a row a loop finds by a reduction of a vector it read, in as many trips as a second one counts: the next
element past the last that is not zero. Breaks if the kernel is refused, or the TOG runs other trips or reads other rows
than the run, which `u` states."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

V, D = 16, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def rtattr_row_reduced_in_a_loop_of_data_tog(n_ptr, w_ptr, u_ptr, o_ptr, V: tl.constexpr, D: tl.constexpr):
        d = tl.arange(0, D)
        of = tl.arange(0, V)
        held = tl.load(n_ptr + of) > 0
        count = tl.minimum(tl.sum(held.to(tl.int32), axis=0), V)
        row = -1
        for t in range(0, count):
            row = tl.min(tl.where(held & (of > row), of, V - 1), axis=0)
            tl.store(u_ptr + t, row)
            tl.store(o_ptr + t * D + d, tl.load(w_ptr + row * D + d))

    return rtattr_row_reduced_in_a_loop_of_data_tog


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = torch.zeros(V, dtype=torch.int32)
    n[torch.tensor([0, 3, 4, 9, 14])] = 2
    return {"n": n, "w": torch.randn(V, D, generator=g)}


def reference(inputs):
    import torch
    rows = inputs["n"].nonzero()[:, 0]
    u, o = torch.zeros(V, dtype=torch.int32), torch.zeros(V, D)
    u[:len(rows)], o[:len(rows)] = rows.to(torch.int32), inputs["w"][rows]
    return {"u": u, "o": o}


SPEC = KernelSpec(
    name="rtattr_row_reduced_in_a_loop_of_data_tog", kernel=kernel,
    signature={"n_ptr": "*i32", "w_ptr": "*fp32", "u_ptr": "*i32", "o_ptr": "*fp32", "V": "constexpr",
               "D": "constexpr"},
    constexprs={"V": V, "D": D},
    args=[Arg("n", IN, "int32", (V,)), Arg("w", IN, "float32", (V, D)), Arg("u", OUT, "int32", (V,)),
          Arg("o", OUT, "float32", (V, D))],
    expect_ir={"3-target-specific.mlir": {"togsim.runtime_attribute.value": 2}},
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
