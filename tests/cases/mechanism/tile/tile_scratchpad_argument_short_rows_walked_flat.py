"""m, the mean over the last dimension of x, 1024 rows of 8 heads of 64 in DRAM, put in the scratchpad (Arg.memory) by
one loop over all of its elements, and read from there by another into y. Breaks if an element of a slot with its
rows over the lanes, which such a loop walks heads first, is put in another's place."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

T, H, F = 1024, 8, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_short_rows_walked_flat(x_ptr, m_ptr, s_ptr, y_ptr, N: tl.constexpr, F: tl.constexpr,
                                                        B: tl.constexpr):
        for n0 in range(0, N, B):
            n = n0 + tl.arange(0, B)
            x = tl.load(x_ptr + n[:, None] * F + tl.arange(0, F)[None, :])
            tl.store(m_ptr + n, tl.sum(x, axis=1) / F)
            tl.store(y_ptr + n, tl.load(s_ptr + n) * 2.0)

    return tile_scratchpad_argument_short_rows_walked_flat


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(T, H, F, generator=g), "s": torch.randn(T, H, generator=g)}


def reference(inputs):
    return {"m": inputs["x"].reshape(T, H, F).mean(2), "y": inputs["s"].reshape(T, H) * 2.0}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_short_rows_walked_flat", kernel=kernel,
    signature={"x_ptr": "*fp32", "m_ptr": "*fp32", "s_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr",
               "F": "constexpr", "B": "constexpr"},
    constexprs={"N": T * H, "F": F, "B": 2048},
    args=[Arg("x", IN, "float32", (T, H, F)), Arg("m", OUT, "float32", (T, H), SCRATCHPAD),
          Arg("s", IN, "float32", (T, H), SCRATCHPAD), Arg("y", OUT, "float32", (T, H))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-5, atol=1e-6,
)
