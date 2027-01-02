"""Pins a value a loop reads at the address the trip before read: each trip loads row `cur` of the table and the next
`cur` from the list, so no array read before the loop holds the rows. Breaks if the kernel is refused, or the TOG's
trip t reads another row than the run's trip t: `u` states the row read before the loop and then each trip's next."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

T, V, D = 6, 13, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def rtattr_pointer_chase_in_loop_tog(next_ptr, w_ptr, u_ptr, o_ptr, T: tl.constexpr, D: tl.constexpr):
        d = tl.arange(0, D)
        cur = tl.load(next_ptr)
        tl.store(u_ptr, cur)
        for t in range(0, T):
            tl.store(o_ptr + t * D + d, tl.load(w_ptr + cur * D + d))
            cur = tl.load(next_ptr + cur)
            tl.store(u_ptr + t + 1, cur)

    return rtattr_pointer_chase_in_loop_tog


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"next": ((torch.arange(V) * 5 + 3) % V).to(torch.int32), "w": torch.randn(V, D, generator=g)}


def reference(inputs):
    import torch
    rows = [int(inputs["next"][0])]
    for _ in range(T):
        rows.append(int(inputs["next"][rows[-1]]))
    return {"u": torch.tensor(rows, dtype=torch.int32), "o": inputs["w"][rows[:T]]}


SPEC = KernelSpec(
    name="rtattr_pointer_chase_in_loop_tog", kernel=kernel,
    signature={"next_ptr": "*i32", "w_ptr": "*fp32", "u_ptr": "*i32", "o_ptr": "*fp32", "T": "constexpr",
               "D": "constexpr"},
    constexprs={"T": T, "D": D},
    args=[Arg("next", IN, "int32", (V,)), Arg("w", IN, "float32", (V, D)), Arg("u", OUT, "int32", (T + 1,)),
          Arg("o", OUT, "float32", (T, D))],
    expect_ir={"3-target-specific.mlir": {"togsim.runtime_attribute.value": 2}},
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
