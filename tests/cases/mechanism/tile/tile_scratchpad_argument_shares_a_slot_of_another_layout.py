"""An argument in the slot of an earlier one (Arg.same_as) of other sizes. Breaks if the two layouts of one slot are
taken without a word."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec
from pytorchsim_triton_compiler.contract.stop import Reason, Stop

R, C = 16, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_shares_a_slot_of_another_layout(x_ptr, o_ptr, z_ptr, R: tl.constexpr, C: tl.constexpr):
        at = tl.arange(0, R)[:, None] * C + tl.arange(0, C)[None, :]
        x = tl.load(x_ptr + at)
        tl.store(o_ptr + at, x * 2)
        tl.store(z_ptr + at, x + 1)

    return tile_scratchpad_argument_shares_a_slot_of_another_layout


def make_inputs(torch, seed=0):
    return {"x": torch.randn(R, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"z": inputs["x"] + 1, "o": inputs["x"] * 2}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_shares_a_slot_of_another_layout", kernel=kernel,
    signature={**dict.fromkeys(("x_ptr", "o_ptr", "z_ptr"), "*fp32"), **dict.fromkeys(("R", "C"), "constexpr")},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (R, C), SCRATCHPAD), Arg("o", OUT, "float32", (R, C), SCRATCHPAD, sizes=(2 * R, C // 2), same_as=0),
          Arg("z", OUT, "float32", (R, C))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect="refuse", expect_stop=Stop("codegen", Reason.SCRATCHPAD_ARGUMENT),
    expect_why="two arguments of one slot that state different layouts of it",
)
