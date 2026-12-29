"""A while loop that loads the next tile as long as the largest element of the one it holds is above a bound: the
branch around the load rests on a float read before the loop and on one read in it.
Breaks it: the kernel is refused because no runtime attribute holds a float, though only a tile graph would read one."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, TILES, BOUND = 8, 32, 4, 10.0


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_while_branches_on_a_float_it_reads_anew_kernel(x_ptr, o_ptr, peak_ptr, tiles, M: tl.constexpr,
                                                            N: tl.constexpr, BOUND: tl.constexpr):
        at = tl.program_id(0) * M * N + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :]
        a = tl.load(x_ptr + at)
        peak = tl.max(tl.max(a, axis=1), axis=0)
        i = 1
        while i < tiles:
            if peak > BOUND:
                a = tl.load(x_ptr + i * M * N + at)
                peak = tl.max(tl.max(a, axis=1), axis=0)
            i += 1
        tl.store(o_ptr + at, a)
        tl.store(peak_ptr + tl.program_id(0), peak)

    return loop_while_branches_on_a_float_it_reads_anew_kernel


def make_inputs(torch, seed=0):
    x = torch.rand((TILES + 1, M, N), generator=torch.Generator().manual_seed(seed), dtype=torch.float32)
    x[:2, 3, 5] += BOUND  # program 0 loads two more tiles, program 1 one
    return {"x": x}


def reference(inputs):
    import torch
    out, peaks = [], []
    for pid in range(2):
        a = inputs["x"][pid]
        for i in range(1, TILES):
            if a.max() > BOUND:
                a = inputs["x"][pid + i]
        out.append(a)
        peaks.append(a.max())
    return {"o": torch.stack(out), "peak": torch.stack(peaks)}


SPEC = KernelSpec(
    name="loop_while_branches_on_a_float_it_reads_anew_kernel", kernel=kernel,
    signature={"x_ptr": "*fp32", "o_ptr": "*fp32", "peak_ptr": "*fp32", "tiles": "i32", "M": "constexpr",
               "N": "constexpr", "BOUND": "constexpr"},
    constexprs={"M": M, "N": N, "BOUND": BOUND},
    args=[Arg("x", IN, "float32", (TILES + 1, M, N)), Arg("o", OUT, "float32", (2, M, N)),
          Arg("peak", OUT, "float32", (2,))],
    grid=(2,), reference=reference, make_inputs=make_inputs, rtol=1e-6, atol=1e-6,
    extra={"scalar_args": [("tiles", "int32_t")], "scalar_values": {"tiles": TILES}},
)
