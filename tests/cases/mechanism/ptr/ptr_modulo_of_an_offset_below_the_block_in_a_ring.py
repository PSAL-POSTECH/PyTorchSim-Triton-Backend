"""Each block reads a ring of N elements shifted back by three, as its block's index plus one laps. Breaks if the laps
are dropped from the dividend and the remainder with them, so the block's first elements are read from before the
ring."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

N, W, G, S = 48, 64, 4, 3


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def ptr_modulo_of_an_offset_below_the_block_in_a_ring(x_ptr, y_ptr, N: tl.constexpr, W: tl.constexpr, S: tl.constexpr):
        pid = tl.program_id(0)
        i = tl.arange(0, W)
        v = tl.load(x_ptr + ((pid + 1) * N + i + (-S)) % N, mask=i < N, other=0.0)
        tl.store(y_ptr + pid * N + i, v, mask=i < N)

    return ptr_modulo_of_an_offset_below_the_block_in_a_ring


def make_inputs(torch, seed=0):
    return {"x": torch.randn(N, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": inputs["x"].roll(S).repeat(G, 1)}


SPEC = KernelSpec(
    name="ptr_modulo_of_an_offset_below_the_block_in_a_ring", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "N": "constexpr", "W": "constexpr", "S": "constexpr"},
    constexprs={"N": N, "W": W, "S": S},
    args=[Arg("x", IN, "float32", (N,)), Arg("y", OUT, "float32", (G, N))],
    grid=(G,), reference=reference, make_inputs=make_inputs,
)
