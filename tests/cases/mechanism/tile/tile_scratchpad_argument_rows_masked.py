"""Rows of a table of 48 rows in the scratchpad (Arg.memory) taken and put at an index, the last row among them, under a
mask that ends inside the tile, for the load in its columns too. Breaks if a masked place is read or written, one that
is not is left out, or the table's tile, 64 rows long, is moved past the slot's end."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, OUT, SCRATCHPAD, Arg, KernelSpec

N, R, M, C, W = 48, 32, 20, 256, 200


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_masked(i_ptr, x_ptr, y_ptr, z_ptr, M, W, R: tl.constexpr, C: tl.constexpr):
        row, column = tl.arange(0, R)[:, None], tl.arange(0, C)[None, :]
        i = tl.load(i_ptr + row, mask=row < M, other=0)
        x = tl.load(x_ptr + i * C + column, mask=(row < M) & (column < W), other=2.0)
        tl.store(y_ptr + row * C + column, x)
        tl.store(z_ptr + i * C + column, x + 1, mask=row < M)

    return tile_scratchpad_argument_rows_masked


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    i = torch.cat([torch.tensor([N - 1]), torch.randperm(N - 1, generator=g)[:M - 1]])
    return {"i": i, "x": torch.randn(N, C, generator=g), "y": torch.zeros(R, C), "z": torch.randn(N, C, generator=g)}


def reference(inputs):
    import torch
    x = inputs["x"][inputs["i"]]
    x[:, W:] = 2.0
    z = inputs["z"].clone()
    z[inputs["i"]] = x + 1
    return {"y": torch.cat([x, torch.full((R - M, C), 2.0)]), "z": z}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_masked", kernel=kernel,
    signature={"i_ptr": "*i64", "x_ptr": "*fp32", "y_ptr": "*fp32", "z_ptr": "*fp32", "M": "i32", "W": "i32",
               "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    extra={"scalar_args": [("M", "int32_t"), ("W", "int32_t")], "scalar_values": {"M": M, "W": W}},
    args=[Arg("i", IN, "int64", (M,)), Arg("x", IN, "float32", (N, C), SCRATCHPAD), Arg("y", OUT, "float32", (R, C)),
          Arg("z", INOUT, "float32", (N, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
