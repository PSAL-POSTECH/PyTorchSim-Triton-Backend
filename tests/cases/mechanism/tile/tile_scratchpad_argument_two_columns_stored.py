"""Two columns of three bf16 tensors of 512 rows of 64 in the scratchpad (Arg.memory): of y from a sum, of z from rows
turned over, of w from DRAM as they are. Breaks if a lane past the two, which holds another column of the slot, writes
there what it happens to hold."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

R, C, N = 512, 64, 2


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_two_columns_stored(x_ptr, t_ptr, y_ptr, z_ptr, w_ptr, R: tl.constexpr,
                                                    C: tl.constexpr, N: tl.constexpr):
        r, c = tl.arange(0, R)[:, None], tl.arange(0, N)[None, :]
        x = tl.load(x_ptr + r * N + c)
        tl.store(y_ptr + r * C + c, x + 1.0)
        t = tl.load(t_ptr + tl.arange(0, N)[:, None] * R + tl.arange(0, R)[None, :])
        tl.store(z_ptr + r * C + c, tl.trans(t))
        tl.store(w_ptr + r * C + c, x)

    return tile_scratchpad_argument_two_columns_stored


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    sizes = {"x": (R, N), "t": (N, R), "y": (R, C), "z": (R, C), "w": (R, C)}
    return {name: torch.randn(*size, generator=g).bfloat16() for name, size in sizes.items()}


def reference(inputs):
    want = {name: inputs[name].clone() for name in ("y", "z", "w")}
    for name, columns in (("y", inputs["x"] + 1.0), ("z", inputs["t"].t()), ("w", inputs["x"])):
        want[name][:, :N] = columns
    return want


SPEC = KernelSpec(
    name="tile_scratchpad_argument_two_columns_stored", kernel=kernel,
    signature={"x_ptr": "*bf16", "t_ptr": "*bf16", "y_ptr": "*bf16", "z_ptr": "*bf16", "w_ptr": "*bf16",
               "R": "constexpr", "C": "constexpr", "N": "constexpr"},
    constexprs={"R": R, "C": C, "N": N},
    args=[Arg("x", IN, "bfloat16", (R, N)), Arg("t", IN, "bfloat16", (N, R)),
          *(Arg(name, INOUT, "bfloat16", (R, C), SCRATCHPAD) for name in ("y", "z", "w"))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
