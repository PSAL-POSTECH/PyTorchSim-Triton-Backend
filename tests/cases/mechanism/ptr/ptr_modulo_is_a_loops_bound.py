"""A remainder of the program that a load of one element masks away and a loop counts its trips by. Breaks it: the loop
is no access, so the load's mask alone drops the remainder and a program past it runs as many trips as its number."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

W, BLOCK, PROGRAMS, OTHER = 4, 32, 6, 7.0


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ptr_modulo_is_a_loops_bound_kernel(x_ptr, c_ptr, o_ptr, W: tl.constexpr, BLOCK: tl.constexpr,
                                           OTHER: tl.constexpr):
        pid = tl.program_id(0)
        at = pid * BLOCK + tl.arange(0, BLOCK)
        wrapped = pid % W
        step = tl.load(c_ptr + wrapped, mask=pid < W, other=OTHER)
        v = tl.load(x_ptr + at)
        for t in range(wrapped):
            v = v * 0.5 + step
        tl.store(o_ptr + at, v)

    return ptr_modulo_is_a_loops_bound_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((PROGRAMS, BLOCK), generator=g), "c": torch.randn(W, generator=g)}


def reference(inputs):
    import torch
    o, step = inputs["x"].clone(), torch.cat([inputs["c"], torch.full((PROGRAMS - W,), OTHER)])
    for pid in range(PROGRAMS):
        for _ in range(pid % W):
            o[pid] = o[pid] * 0.5 + step[pid]
    return {"o": o}


SPEC = KernelSpec(
    name="ptr_modulo_is_a_loops_bound_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "c_ptr": "*fp32", "o_ptr": "*fp32", "W": "constexpr", "BLOCK": "constexpr",
               "OTHER": "constexpr"},
    constexprs={"W": W, "BLOCK": BLOCK, "OTHER": OTHER},
    args=[Arg("x", IN, "float32", (PROGRAMS, BLOCK)), Arg("c", IN, "float32", (W,)),
          Arg("o", OUT, "float32", (PROGRAMS, BLOCK))],
    grid=(PROGRAMS,), reference=reference, make_inputs=make_inputs,
)
