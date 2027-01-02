"""Rows put into a table in the scratchpad (Arg.memory) at the places an index gives, the other rows kept, then into
one whose rows are in two parts. Breaks if a store at an index per row is refused, or changes a row the index does not
name."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

N, R, H, C = 64, 32, 2, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_scattered(i_ptr, x_ptr, y_ptr, z_ptr, N: tl.constexpr, R: tl.constexpr,
                                                H: tl.constexpr, C: tl.constexpr):
        row, column = tl.arange(0, R)[:, None], tl.arange(0, C)[None, :]
        at = tl.load(i_ptr + row)
        tl.store(y_ptr + at * C + column, tl.load(x_ptr + row * H * C + column))
        row, column = tl.arange(0, R)[:, None, None], tl.arange(0, C)[None, None, :]
        part = tl.arange(0, H)[None, :, None]
        x = tl.load(x_ptr + row * H * C + part * C + column)
        tl.store(z_ptr + part * N * C + tl.load(i_ptr + row) * C + column, x)

    return tile_scratchpad_argument_rows_scattered


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"i": torch.randperm(N, generator=g)[:R], "x": torch.randn(R, H, C, generator=g),
            "y": torch.randn(N, C, generator=g), "z": torch.randn(H, N, C, generator=g)}


def reference(inputs):
    import torch
    y, z = inputs["y"].clone(), inputs["z"].clone()
    y[inputs["i"]] = inputs["x"][:, 0]
    z[:, inputs["i"]] = inputs["x"].transpose(0, 1)
    return {"y": y, "z": z}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_scattered", kernel=kernel,
    signature={"i_ptr": "*i64", "x_ptr": "*fp32", "y_ptr": "*fp32", "z_ptr": "*fp32", "N": "constexpr",
               "R": "constexpr", "H": "constexpr", "C": "constexpr"},
    constexprs={"N": N, "R": R, "H": H, "C": C},
    args=[Arg("i", IN, "int64", (R,)), Arg("x", IN, "float32", (R, H, C)),
          Arg("y", INOUT, "float32", (N, C), SCRATCHPAD), Arg("z", INOUT, "float32", (H, N, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
