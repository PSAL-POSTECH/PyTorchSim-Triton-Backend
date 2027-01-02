"""The first 2 of the 64 elements of each of 16 rows of 32 heads, written from a slot of pairs in two steps of 128, the
second of which the mask leaves nothing of. Breaks if that step's load, which has lost the mask with its pad, is refused
for what it would read past the slot's rows, or if the step writes."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

H, R, C, N = 32, 16, 64, 2


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_part_stored_in_a_step_past_it(x_ptr, y_ptr, H: tl.constexpr, R: tl.constexpr,
                                                               C: tl.constexpr, N: tl.constexpr):
        h = tl.arange(0, H)[:, None, None]
        for row in range(0, R, 2):
            r = row + tl.arange(0, 2)[None, :, None]
            for start in range(0, N + 128, 128):
                c = start + tl.arange(0, N)[None, None, :]
                x = tl.load(x_ptr + (h * R + r) * N + c, mask=c < N)
                tl.store(y_ptr + (h * R + r) * C + c, x, mask=c < N)

    return tile_scratchpad_argument_part_stored_in_a_step_past_it


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(H, R, N, generator=g), "y": torch.randn(H, R, C, generator=g)}


def reference(inputs):
    y = inputs["y"].clone()
    y[..., :N] = inputs["x"]
    return {"y": y}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_part_stored_in_a_step_past_it", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "H": "constexpr", "R": "constexpr", "C": "constexpr",
               "N": "constexpr"},
    constexprs={"H": H, "R": R, "C": C, "N": N},
    args=[Arg("x", IN, "float32", (H * R * N,), SCRATCHPAD, sizes=(R, H, N), strides=(N, R * N, 1), assigned=True),
          Arg("y", INOUT, "float32", (H * R * C,), SCRATCHPAD, sizes=(R, H, C), strides=(C, R * C, 1), assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0)
