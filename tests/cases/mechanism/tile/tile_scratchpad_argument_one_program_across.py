"""x of 96 columns doubled into y, both in the scratchpad (Arg.memory), by programs on a grid of rows by blocks of 128
columns, of which there is one. Breaks if a tile that starts at its program id times 128 is refused for starting in
another lane than the first: no launch has the program that would."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, BR, BC = 32, 96, 8, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_one_program_across(x_ptr, y_ptr, C: tl.constexpr, BR: tl.constexpr,
                                                    BC: tl.constexpr):
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        at, live = r[:, None] * C + c[None, :], (c < C)[None, :]
        tl.store(y_ptr + at, tl.load(x_ptr + at, mask=live, other=0.0) * 2.0, mask=live)

    return tile_scratchpad_argument_one_program_across


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randint(-8, 8, (R, C), generator=g).to(torch.float32)}


def reference(inputs):
    return {"y": inputs["x"] * 2}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_one_program_across", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "C": "constexpr", "BR": "constexpr", "BC": "constexpr"},
    constexprs={"C": C, "BR": BR, "BC": BC},
    args=[Arg("x", IN, "float32", (R, C), SCRATCHPAD), Arg("y", OUT, "float32", (R, C), SCRATCHPAD)],
    grid=(R // BR, 1), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
