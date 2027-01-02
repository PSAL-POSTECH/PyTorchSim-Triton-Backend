"""Pins a table of rows the kernel writes before the loop that reads it, over what the launch found there: an array
read before the loop could be the table of before. Breaks if the kernel is refused, or the TOG's trip t reads another
row than the run's, which `u` states."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT, INOUT

T, V, D = 8, 13, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def rtattr_table_the_kernel_writes_tog(rows_ptr, w_ptr, u_ptr, o_ptr, T: tl.constexpr, V: tl.constexpr,
                                           D: tl.constexpr):
        d = tl.arange(0, D)
        of = tl.arange(0, T)
        tl.store(rows_ptr + of, (tl.load(rows_ptr + of) * 3 + of) % V)
        for t in range(0, T):
            row = tl.load(rows_ptr + t)
            tl.store(u_ptr + t, row)
            tl.store(o_ptr + t * D + d, tl.load(w_ptr + row * D + d))

    return rtattr_table_the_kernel_writes_tog


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"rows": torch.randint(0, V, (T,), generator=g).to(torch.int32), "w": torch.randn(V, D, generator=g)}


def reference(inputs):
    import torch
    rows = (inputs["rows"] * 3 + torch.arange(T, dtype=torch.int32)) % V
    return {"rows": rows, "u": rows, "o": inputs["w"][rows.long()]}


SPEC = KernelSpec(
    name="rtattr_table_the_kernel_writes_tog", kernel=kernel,
    signature={"rows_ptr": "*i32", "w_ptr": "*fp32", "u_ptr": "*i32", "o_ptr": "*fp32", "T": "constexpr",
               "V": "constexpr", "D": "constexpr"},
    constexprs={"T": T, "V": V, "D": D},
    args=[Arg("rows", INOUT, "int32", (T,)), Arg("w", IN, "float32", (V, D)), Arg("u", OUT, "int32", (T,)),
          Arg("o", OUT, "float32", (T, D))],
    expect_ir={"3-target-specific.mlir": {"togsim.runtime_attribute.value": 1}},
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
