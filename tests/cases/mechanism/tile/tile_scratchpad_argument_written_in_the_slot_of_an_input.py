"""An output in the slot of an input (Arg.same_as). Breaks if the output's image, which holds nothing yet, is copied
into the slot over the input before the kernel runs."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C = 16, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_written_in_the_slot_of_an_input(x_ptr, o_ptr, z_ptr, R: tl.constexpr, C: tl.constexpr):
        at = tl.arange(0, R)[:, None] * C + tl.arange(0, C)[None, :]
        x = tl.load(x_ptr + at)
        tl.store(o_ptr + at, x * 2)
        tl.store(z_ptr + at, x + 1)

    return tile_scratchpad_argument_written_in_the_slot_of_an_input


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"z": inputs["x"] + 1, "o": inputs["x"] * 2}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_written_in_the_slot_of_an_input", kernel=kernel,
    signature={**dict.fromkeys(("x_ptr", "o_ptr", "z_ptr"), "*fp32"), **dict.fromkeys(("R", "C"), "constexpr")},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (R, C), SCRATCHPAD), Arg("o", OUT, "float32", (R, C), SCRATCHPAD, same_as=0),
          Arg("z", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
