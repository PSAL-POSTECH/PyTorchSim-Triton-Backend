"""Rows of each block put into the scratchpad's last slot (Arg.memory) at the places an index gives, its rows no power of
two. Breaks if the store writes the slot back past its end: the timing run has no memory there."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

N, R, H, C = 60, 32, 4, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_rows_scattered_to_its_end(i_ptr, x_ptr, y_ptr, N: tl.constexpr, R: tl.constexpr,
                                                           H: tl.constexpr, C: tl.constexpr):
        row, column, part = tl.arange(0, R)[None, :, None], tl.arange(0, C)[None, None, :], tl.arange(0, H)[:, None, None]
        x = tl.load(x_ptr + part * R * C + row * C + column)
        tl.store(y_ptr + part * N * C + tl.load(i_ptr + row) * C + column, x)

    return tile_scratchpad_argument_rows_scattered_to_its_end


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"i": torch.randperm(N, generator=g)[:R], "x": torch.randn(H, R, C, generator=g).to(torch.bfloat16),
            "y": torch.randn(H, N, C, generator=g).to(torch.bfloat16)}


def reference(inputs):
    y = inputs["y"].clone()
    y[:, inputs["i"]] = inputs["x"]
    return {"y": y}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_rows_scattered_to_its_end", kernel=kernel,
    signature={"i_ptr": "*i64", "x_ptr": "*bf16", "y_ptr": "*bf16", "N": "constexpr", "R": "constexpr",
               "H": "constexpr", "C": "constexpr"},
    constexprs={"N": N, "R": R, "H": H, "C": C},
    args=[Arg("i", IN, "int64", (R,)), Arg("x", IN, "bfloat16", (H, R, C)),
          Arg("y", INOUT, "bfloat16", (H, N, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
