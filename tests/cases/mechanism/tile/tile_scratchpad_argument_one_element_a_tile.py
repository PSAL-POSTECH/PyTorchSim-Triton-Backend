"""x, 32 matrices of 100 x 192 in DRAM, times s, one value a matrix in the scratchpad (Arg.memory), the matrix that a
loop is at. Breaks if a tile of one element, which every lane holds, does not get the value the one lane of the slot
has."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

B, R, C = 32, 100, 192


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_one_element_a_tile(x_ptr, s_ptr, y_ptr, B: tl.constexpr, R: tl.constexpr,
                                                    C: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
        r, c = tl.arange(0, BR)[:, None], tl.arange(0, BC)[None, :]
        mask = (r < R) & (c < C)
        for b in range(B):
            at = b * R * C + r * C + c
            s = tl.load(tl.broadcast_to(s_ptr + b, (BR, BC)))
            tl.store(y_ptr + at, tl.load(x_ptr + at, mask=mask, other=0.0) * s, mask=mask)

    return tile_scratchpad_argument_one_element_a_tile


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(B * R * C, generator=g), "s": torch.randn(B, generator=g)}


def reference(inputs):
    return {"y": (inputs["x"].reshape(B, R, C) * inputs["s"].reshape(B, 1, 1)).reshape(-1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_one_element_a_tile", kernel=kernel,
    signature={"x_ptr": "*fp32", "s_ptr": "*fp32", "y_ptr": "*fp32", "B": "constexpr", "R": "constexpr",
               "C": "constexpr", "BR": "constexpr", "BC": "constexpr"},
    constexprs={"B": B, "R": R, "C": C, "BR": 128, "BC": 256},
    args=[Arg("x", IN, "float32", (B * R * C,)), Arg("s", IN, "float32", (B,), SCRATCHPAD),
          Arg("y", OUT, "float32", (B * R * C,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
