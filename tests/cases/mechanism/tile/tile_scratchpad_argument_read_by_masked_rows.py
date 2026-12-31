"""x, 64 kernels of 7 rows of 21 taps in the scratchpad (Arg.memory), whose lanes hold the kernels, summed 4 rows of
32 taps at a time under a mask. Breaks if the second tile, whose masked elements alone lie past the kernel, is
refused."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

O, H, W = 64, 7, 21


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_read_by_masked_rows(x_ptr, y_ptr, O: tl.constexpr, H: tl.constexpr, W: tl.constexpr):
        o = tl.program_id(0) * O + tl.arange(0, O)
        w = tl.arange(0, 32)[None, :, None]
        acc = tl.zeros((O,), dtype=tl.float32)
        for start in tl.static_range(0, H, 4):
            h = start + tl.arange(0, 4)[:, None, None]
            x = tl.load(x_ptr + h * W + w + o[None, None, :] * (H * W), mask=(h < H) & (w < W), other=0.0)
            acc += tl.sum(x.reshape(4 * 32, O), axis=0)
        tl.store(y_ptr + o, acc)

    return tile_scratchpad_argument_read_by_masked_rows


def make_inputs(torch, seed=0):
    return {"x": torch.randn(O * H * W, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"].view(O, H * W).sum(1)}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_read_by_masked_rows", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "O": "constexpr", "H": "constexpr", "W": "constexpr"},
    constexprs={"O": O, "H": H, "W": W},
    args=[Arg("x", IN, "float32", (O * H * W,), SCRATCHPAD, sizes=(O, 3, 7, 7)),
          Arg("y", OUT, "float32", (O,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-5, atol=1e-5,
)
