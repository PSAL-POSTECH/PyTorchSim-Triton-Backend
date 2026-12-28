"""Loads and a store masked by an unsigned compare: `(i - 3) < 20`, false for the first three, whose difference wraps,
and `i < m` for an m of -1, true for all. Breaks it: the compare read as a signed one, true for the three, not for m."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

GRID, BLOCK, LOW, WIDTH, N, M, OTHER = 2, 32, 3, 20, 40, -1, 7.0


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_unsigned_index_below_zero_kernel(x_ptr, a_ptr, b_ptr, c_ptr, d_ptr, e_ptr, n, m, BLOCK: tl.constexpr,
                                              LOW: tl.constexpr, WIDTH: tl.constexpr, OTHER: tl.constexpr):
        i = tl.arange(0, BLOCK)
        at = tl.program_id(0) * BLOCK + i
        tl.store(a_ptr + at, tl.load(x_ptr + at, mask=(i - LOW).to(tl.uint32) < WIDTH, other=OTHER))
        x = tl.load(x_ptr + at, mask=(at - LOW).to(tl.uint32) < n, other=OTHER)
        tl.store(b_ptr + at, x)
        tl.store(c_ptr + at, tl.load(x_ptr + at, mask=(at - LOW).to(tl.uint32) < 2147483648, other=OTHER))
        tl.store(d_ptr + at, x + 1.0, mask=(at - LOW).to(tl.uint32) < n)
        tl.store(e_ptr + at, tl.load(x_ptr + at, mask=at.to(tl.uint32) < m.to(tl.uint32), other=OTHER))

    return mask_unsigned_index_below_zero_kernel


def make_inputs(torch, seed=0):
    return {"x": torch.randn((GRID * BLOCK,), generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    import torch
    x, at = inputs["x"], torch.arange(GRID * BLOCK)
    i, other = at % BLOCK, torch.tensor(OTHER)
    inside = (at >= LOW) & (at - LOW < N)
    return {"a": torch.where((i >= LOW) & (i - LOW < WIDTH), x, other), "b": torch.where(inside, x, other),
            "c": torch.where(at >= LOW, x, other), "d": torch.where(inside, x + 1.0, torch.tensor(0.0)), "e": x}


SPEC = KernelSpec(
    name="mask_unsigned_index_below_zero_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "a_ptr": "*fp32", "b_ptr": "*fp32", "c_ptr": "*fp32", "d_ptr": "*fp32",
               "e_ptr": "*fp32", "n": "i32", "m": "i32", "BLOCK": "constexpr", "LOW": "constexpr",
               "WIDTH": "constexpr", "OTHER": "constexpr"},
    constexprs={"BLOCK": BLOCK, "LOW": LOW, "WIDTH": WIDTH, "OTHER": OTHER},
    args=[Arg("x", IN, "float32", (GRID * BLOCK,))] + [Arg(o, OUT, "float32", (GRID * BLOCK,)) for o in "abcde"],
    extra={"scalar_args": [("n", "int32_t"), ("m", "int32_t")], "scalar_values": {"n": N, "m": M}},
    grid=(GRID,), reference=reference, make_inputs=make_inputs,
)
