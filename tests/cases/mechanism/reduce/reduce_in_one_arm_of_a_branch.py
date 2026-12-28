"""A row sum made in one arm of a branch, of a tile that is stored behind the branch too. Breaks it: the pass that puts
a tile's op into its reduce looks for that store among the ops of the arm."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

R, C, PROGRAMS = 128, 16, 2


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_in_one_arm_of_a_branch_kernel(x_ptr, s_ptr, o_ptr, R: tl.constexpr, C: tl.constexpr):
        pid = tl.program_id(0)
        rows = tl.arange(0, R)
        at = (pid * R + rows)[:, None] * C + tl.arange(0, C)[None, :]
        half = tl.load(x_ptr + at) * 0.5
        total = tl.zeros((R,), dtype=tl.float32)
        if pid == 0:
            total = tl.sum(half, axis=1)
        tl.store(s_ptr + pid * R + rows, total)
        tl.store(o_ptr + at, half)

    return reduce_in_one_arm_of_a_branch_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn((PROGRAMS * R, C), generator=g)}


def reference(inputs):
    half = inputs["x"] * 0.5
    total = half.sum(1)
    total[R:] = 0
    return {"s": total, "o": half}


SPEC = KernelSpec(
    name="reduce_in_one_arm_of_a_branch_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "s_ptr": "*fp32", "o_ptr": "*fp32", "R": "constexpr", "C": "constexpr"},
    constexprs={"R": R, "C": C},
    args=[Arg("x", IN, "float32", (PROGRAMS * R, C)), Arg("s", OUT, "float32", (PROGRAMS * R,)),
          Arg("o", OUT, "float32", (PROGRAMS * R, C))],
    grid=(PROGRAMS,), reference=reference, make_inputs=make_inputs,
)
