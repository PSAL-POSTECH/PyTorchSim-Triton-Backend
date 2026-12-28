"""A remainder that a load masks away and a loop reads too. Breaks it: what the loop hands on is not followed to the
store that keeps every row, so the load's mask alone drops the remainder, for the loop as well."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

W, BLOCK, TRIPS, OTHER = 48, 64, 2, -3.0


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ptr_modulo_handed_on_by_a_loop_kernel(x_ptr, y_ptr, o_ptr, W: tl.constexpr, BLOCK: tl.constexpr,
                                              TRIPS: tl.constexpr, OTHER: tl.constexpr):
        i = tl.arange(0, BLOCK)
        wrapped = i % W
        v = tl.load(x_ptr + wrapped, mask=i < W, other=OTHER)
        for t in range(TRIPS):
            v = tl.where(wrapped >= 5, v, v + tl.load(y_ptr + t * BLOCK + i))
        tl.store(o_ptr + i, v)

    return ptr_modulo_handed_on_by_a_loop_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(W, generator=g), "y": torch.randn((TRIPS, BLOCK), generator=g)}


def reference(inputs):
    import torch
    i = torch.arange(BLOCK)
    v = torch.cat([inputs["x"], torch.full((BLOCK - W,), OTHER)])
    return {"o": torch.where(i % W >= 5, v, v + inputs["y"].sum(0))}


SPEC = KernelSpec(
    name="ptr_modulo_handed_on_by_a_loop_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "o_ptr": "*fp32", "W": "constexpr", "BLOCK": "constexpr",
               "TRIPS": "constexpr", "OTHER": "constexpr"},
    constexprs={"W": W, "BLOCK": BLOCK, "TRIPS": TRIPS, "OTHER": OTHER},
    args=[Arg("x", IN, "float32", (W,)), Arg("y", IN, "float32", (TRIPS, BLOCK)), Arg("o", OUT, "float32", (BLOCK,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
