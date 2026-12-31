"""x, 8 rows of 256 in the scratchpad (Arg.memory), read past the lanes under a bound that leaves nothing of it in any
program, as the last trip of a loop over joined tensors reads the first. Breaks if the lane rounds a bound can end in
are taken to be at least one: the tile is the pad."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, P = 8, 256, 2


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_bound_leaves_nothing(x_ptr, z_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr):
        p, r, c = tl.program_id(0), tl.arange(0, R)[:, None], tl.arange(0, C)[None, :]
        x = tl.load(x_ptr + r * C + c, mask=c < -p * C, other=1.0)
        z = tl.load(z_ptr + p * R * C + r * C + c)
        tl.store(y_ptr + p * R * C + r * C + c, x + z)

    return tile_scratchpad_argument_bound_leaves_nothing


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((R, C), generator=g), "z": torch.randn((P, R, C), generator=g)}


def reference(inputs):
    return {"y": inputs["z"] + 1}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_bound_leaves_nothing", kernel=kernel,
    signature={"x_ptr": "*fp32", "z_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (R, C), SCRATCHPAD), Arg("z", IN, "float32", (P, R, C)),
          Arg("y", OUT, "float32", (P, R, C))],
    grid=(P,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
