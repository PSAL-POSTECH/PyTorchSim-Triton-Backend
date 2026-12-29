"""How many elements of each row lie before its length: the reduced axis is one of an index alone, no loaded tile has
it. Breaks it: the op that makes the mask put into the reduce, whose loop then has no bound."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, C = 128, 64


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_a_mask_by_row_lengths_kernel(n_ptr, o_ptr, R: tl.constexpr, C: tl.constexpr):
        rows = tl.arange(0, R)
        inside = tl.arange(0, C)[None, :] < tl.load(n_ptr + rows)[:, None]
        tl.store(o_ptr + rows, tl.sum(inside.to(tl.int32), axis=1))

    return reduce_a_mask_by_row_lengths_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"n": torch.randint(0, C + 1, (R,), generator=g, dtype=torch.int32)}


def reference(inputs):
    return {"o": inputs["n"]}


SPEC = KernelSpec(
    name="reduce_a_mask_by_row_lengths_kernel", kernel=kernel,
    signature={"n_ptr": "*i32", "o_ptr": "*i32", "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("n", IN, "int32", (R,)), Arg("o", OUT, "int32", (R,))],
    grid=(1,), reference=reference, make_inputs=make_inputs,
)
