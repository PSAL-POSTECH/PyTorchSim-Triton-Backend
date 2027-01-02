"""Pins a row read through two tables in one trip, remap[bt[t]]: the second is read at a value of the first, so no array
read before the loop holds it. Breaks if the kernel is refused, or the TOG's trip t reads another row than the run's,
which `u` states."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

S, T, V, D = 2, 4, 13, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def rtattr_two_levels_in_one_trip_tog(bt_ptr, remap_ptr, w_ptr, u_ptr, o_ptr, T: tl.constexpr, D: tl.constexpr):
        pid = tl.program_id(0)
        d = tl.arange(0, D)
        for t in range(0, T):
            row = tl.load(remap_ptr + tl.load(bt_ptr + pid * T + t))
            tl.store(u_ptr + pid * T + t, row)
            tl.store(o_ptr + (pid * T + t) * D + d, tl.load(w_ptr + row * D + d))

    return rtattr_two_levels_in_one_trip_tog


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"bt": torch.randint(0, V, (S * T,), generator=g).to(torch.int32),
            "remap": torch.randperm(V, generator=g).to(torch.int32), "w": torch.randn(V, D, generator=g)}


def reference(inputs):
    rows = inputs["remap"][inputs["bt"].long()]
    return {"u": rows, "o": inputs["w"][rows.long()]}


SPEC = KernelSpec(
    name="rtattr_two_levels_in_one_trip_tog", kernel=kernel,
    signature={"bt_ptr": "*i32", "remap_ptr": "*i32", "w_ptr": "*fp32", "u_ptr": "*i32", "o_ptr": "*fp32",
               "T": "constexpr", "D": "constexpr"},
    constexprs={"T": T, "D": D},
    args=[Arg("bt", IN, "int32", (S * T,)), Arg("remap", IN, "int32", (V,)), Arg("w", IN, "float32", (V, D)),
          Arg("u", OUT, "int32", (S * T,)), Arg("o", OUT, "float32", (S * T, D))],
    grid=(S,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
