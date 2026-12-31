"""x, 64 kernels of 64 channels of 3 x 3 taps in DRAM, copied a tap of a kernel's every channel at a time into the
scratchpad (Arg.memory), whose lanes hold the channels. Breaks if the row of a tile that a loop over the kernels and one
over the taps start is not the slot's."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

O, C, K = 64, 64, 9


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_stored_a_row_of_each_matrix(x_ptr, y_ptr, O: tl.constexpr, C: tl.constexpr,
                                                             K: tl.constexpr):
        c = tl.arange(0, C)[None, :]
        for o in range(0, O):
            for start in range(0, K):
                at = o * C * K + start + tl.arange(0, 1)[:, None] + c * K
                tl.store(y_ptr + at, tl.load(x_ptr + at))

    return tile_scratchpad_argument_stored_a_row_of_each_matrix


def make_inputs(torch, seed=0):
    return {"x": torch.randn(O * C * K, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_stored_a_row_of_each_matrix", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "O": "constexpr", "C": "constexpr", "K": "constexpr"},
    constexprs={"O": O, "C": C, "K": K},
    args=[Arg("x", IN, "float32", (O * C * K,)),
          Arg("y", OUT, "float32", (O * C * K,), SCRATCHPAD, sizes=(O, C, 3, 3))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
)
