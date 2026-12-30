"""x @ w's transpose, w in the scratchpad (Arg.memory) read 256 of its 512 rows and of its 1024 columns a trip. Breaks if
the slot is copied to a tile each trip, or if a trip's rows are taken to be a lane round of the slot long: the loads are
x's, w's, the running sums', those of the sum of a lane's rounds and of the transposed ones, and the result's."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, C, B = 512, 1024, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_reshaped_in_a_loop(x_ptr, w_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr,
                                                    B: tl.constexpr):
        k = tl.arange(0, B)
        for row in range(0, R, B):
            acc = tl.zeros((B, B), dtype=tl.float32)
            for at in range(0, C, B):
                acc += tl.load(x_ptr + at + k)[None, :] * tl.load(w_ptr + (row + k[:, None]) * C + at + k[None, :])
            tl.store(y_ptr + row + k, tl.sum(acc, axis=1))

    return tile_scratchpad_argument_reshaped_in_a_loop


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(C, generator=g), "w": torch.randn(R, C, generator=g)}


def reference(inputs):
    return {"y": inputs["w"].reshape(R, C) @ inputs["x"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_reshaped_in_a_loop", kernel=kernel,
    signature={"x_ptr": "*fp32", "w_ptr": "*fp32", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr",
               "B": "constexpr"},
    constexprs={"R": R, "C": C, "B": B},
    args=[Arg("x", IN, "float32", (C,), SCRATCHPAD), Arg("w", IN, "float32", (R, C), SCRATCHPAD),
          Arg("y", OUT, "float32", (R,), SCRATCHPAD)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-4,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.transfer": 0, "affine.vector_load": 6}},
)
