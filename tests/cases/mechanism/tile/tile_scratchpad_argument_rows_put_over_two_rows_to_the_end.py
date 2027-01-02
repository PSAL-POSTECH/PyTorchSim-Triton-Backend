"""100 rows of 512 put by a tile of 128 at an index into a tensor in the scratchpad (Arg.memory) of two rows of 256 for
each. Breaks if a masked row is put, or the second row of one that is not is left out."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

N, B, H, C = 100, 128, 2, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_put_over_two_rows_to_the_end(i_ptr, x_ptr, y_ptr, N, B: tl.constexpr,
                                                                 W: tl.constexpr):
        row, column = tl.arange(0, B)[:, None], tl.arange(0, W)[None, :]
        at = tl.load(i_ptr + row, mask=row < N, other=0)
        x = tl.load(x_ptr + row * W + column, mask=row < N)
        at = tl.where(at < 0, at + N, at)
        tl.store(y_ptr + at * W + column, x, mask=row < N)

    return tile_scratchpad_argument_rows_put_over_two_rows_to_the_end


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    i = torch.randperm(N, generator=g)
    return {"i": torch.where(i % 3 == 0, i - N, i), "x": torch.randn(N, H * C, generator=g).bfloat16(),
            "y": torch.randn(N, 1, H, C, generator=g).bfloat16()}


def reference(inputs):
    y = inputs["y"].clone()
    y[inputs["i"]] = inputs["x"].reshape(N, 1, H, C)
    return {"y": y}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_put_over_two_rows_to_the_end", kernel=kernel,
    signature={"i_ptr": "*i64", "x_ptr": "*bf16", "y_ptr": "*bf16", "N": "i32", "B": "constexpr",
               "W": "constexpr"},
    constexprs={"B": B, "W": H * C},
    extra={"scalar_args": [("N", "int32_t")], "scalar_values": {"N": N}},
    args=[Arg("i", IN, "int64", (N,), SCRATCHPAD), Arg("x", IN, "bfloat16", (N, H * C), SCRATCHPAD),
          Arg("y", INOUT, "bfloat16", (N, 1, H, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
