"""One comparison of rows of 40 elements picks the values of two outputs: what it says stays in the scratchpad between
the two loops over the rows, one byte an element, as llc reads no 40 bits at once. Breaks it: those bytes packed to bits."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, COLS = 128, 40, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_of_40_elements_kept_for_two_selects_kernel(x_ptr, y_ptr, o_ptr, s_ptr, M: tl.constexpr, N: tl.constexpr,
                                                        COLS: tl.constexpr):
        row, col = tl.arange(0, M)[:, None], tl.arange(0, COLS)[None, :]
        x = tl.load(x_ptr + row * N + col, col < N, other=0.0)
        y = tl.load(y_ptr + row * N + col, col < N, other=0.0)
        tl.store(o_ptr + row * N + col, tl.where(y > x, y, y * 0.5), col < N)
        tl.store(s_ptr + row * N + col, tl.where(y > x, y, y * -0.375), col < N)

    return mask_of_40_elements_kept_for_two_selects_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(M * N, generator=g) for k in ("x", "y")}


def reference(inputs):
    import torch
    x, y = inputs["x"], inputs["y"]
    return {"o": torch.where(y > x, y, y * 0.5), "s": torch.where(y > x, y, y * -0.375)}


SPEC = KernelSpec(
    name="mask_of_40_elements_kept_for_two_selects_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "o_ptr": "*fp32", "s_ptr": "*fp32", "M": "constexpr",
               "N": "constexpr", "COLS": "constexpr"},
    constexprs={"M": M, "N": N, "COLS": COLS},
    args=[Arg("x", IN, "float32", (M * N,)), Arg("y", IN, "float32", (M * N,)),
          Arg("o", OUT, "float32", (M * N,)), Arg("s", OUT, "float32", (M * N,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
