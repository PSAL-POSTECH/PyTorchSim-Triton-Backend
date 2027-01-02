"""One element of three in the scratchpad, each written to a tensor of its own. Breaks if a tile of one element at a
place known here is refused."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

N = 3


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def tile_scratchpad_argument_one_of_its_elements(x_ptr, y_ptr, z_ptr, w_ptr):
        tl.store(y_ptr + tl.arange(0, 1), tl.broadcast_to(tl.load(x_ptr), [1]))
        tl.store(z_ptr + tl.arange(0, 1), tl.broadcast_to(tl.load(x_ptr + 1), [1]))
        tl.store(w_ptr + tl.arange(0, 1), tl.broadcast_to(tl.load(x_ptr + 2), [1]))

    return tile_scratchpad_argument_one_of_its_elements


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(N, generator=g)}


def reference(inputs):
    x = inputs["x"]
    return {"y": x[:1], "z": x[1:2], "w": x[2:]}


SPEC = KernelSpec(
    name="tile_scratchpad_argument_one_of_its_elements", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "z_ptr": "*fp32", "w_ptr": "*fp32"},
    constexprs={},
    args=[Arg("x", IN, "float32", (N,), SCRATCHPAD), Arg("y", OUT, "float32", (1,)), Arg("z", OUT, "float32", (1,)),
          Arg("w", OUT, "float32", (1,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
