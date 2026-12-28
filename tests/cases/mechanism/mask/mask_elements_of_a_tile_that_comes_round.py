"""4 rows of 128, element `f` at `f % 256` of a tensor of 256, each masked by a loaded one: rows 2 and 3 are rows 0 and
1 again. Breaks it: the tile cut at the end of the tensor, though no address reaches it."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

ROWS, COLS, SIZE, OTHER = 4, 128, 256, 7.0


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def mask_elements_of_a_tile_that_comes_round_kernel(x_ptr, m_ptr, o_ptr, ROWS: tl.constexpr, COLS: tl.constexpr,
                                                        SIZE: tl.constexpr, OTHER: tl.constexpr):
        f = tl.arange(0, ROWS)[:, None] * COLS + tl.arange(0, COLS)[None, :]
        keep = tl.load(m_ptr + f) > 0
        tl.store(o_ptr + f, tl.load(x_ptr + f % SIZE, mask=keep, other=OTHER))

    return mask_elements_of_a_tile_that_comes_round_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((SIZE,), generator=g), "m": torch.randint(0, 2, (ROWS * COLS,), generator=g).int()}


def reference(inputs):
    import torch
    f = torch.arange(ROWS * COLS)
    return {"o": torch.where(inputs["m"] > 0, inputs["x"][f % SIZE], torch.tensor(OTHER))}


SPEC = KernelSpec(
    name="mask_elements_of_a_tile_that_comes_round_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "m_ptr": "*i32", "o_ptr": "*fp32", "ROWS": "constexpr", "COLS": "constexpr",
               "SIZE": "constexpr", "OTHER": "constexpr"},
    constexprs={"ROWS": ROWS, "COLS": COLS, "SIZE": SIZE, "OTHER": OTHER},
    args=[Arg("x", IN, "float32", (SIZE,)), Arg("m", IN, "int32", (ROWS * COLS,)),
          Arg("o", OUT, "float32", (ROWS * COLS,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
