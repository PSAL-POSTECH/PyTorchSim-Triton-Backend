"""One value a row, one value a column and one value in all, each in the scratchpad (Arg.memory) and read as a whole
tile: each is read once, in the lanes its own tensor has, and broadcast to a tile that stays in the scratchpad. Breaks if
the repeated tile's lanes are taken for the tensor's, or if each lane reads the one value from its own bank."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 64, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_repeated(x_ptr, s_ptr, t_ptr, b_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr):
        r, c = tl.arange(0, R)[:, None], tl.arange(0, C)[None, :]
        x = tl.load(x_ptr + r * C + c)
        x = x * tl.load(s_ptr + r + 0 * c) + tl.load(t_ptr + 0 * r + c)
        tl.store(y_ptr + r * C + c, x + tl.load(b_ptr + 0 * r + 0 * c))

    return tile_scratchpad_argument_repeated


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {n: torch.randint(-999, 999, shape, generator=g, dtype=torch.int32)
            for n, shape in (("x", (R, C)), ("s", (R,)), ("t", (C,)), ("b", (1,)))}


def reference(inputs):
    return {"y": inputs["x"] * inputs["s"][:, None] + inputs["t"][None, :] + inputs["b"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_repeated", kernel=kernel,
    signature={"x_ptr": "*i32", "s_ptr": "*i32", "t_ptr": "*i32", "b_ptr": "*i32", "y_ptr": "*i32", "R": "constexpr",
               "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "int32", (R, C)), Arg("s", IN, "int32", (R,), SCRATCHPAD),
          Arg("t", IN, "int32", (C,), SCRATCHPAD), Arg("b", IN, "int32", (1,), SCRATCHPAD),
          Arg("y", OUT, "int32", (R, C), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
