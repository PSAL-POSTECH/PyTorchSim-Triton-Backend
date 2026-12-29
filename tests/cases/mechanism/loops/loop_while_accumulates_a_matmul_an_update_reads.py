"""A while loop whose trips, from the program's own on, add a matmul to a tile and update another tile with the sum.
Breaks it: the update takes the sum at the matmul's pops, no op behind it reads the tile, and it is not stored for the
matmul of the next trip."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

M, N, K, TRIPS, PROGRAMS = 32, 32, 16, 3, 2


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def loop_while_accumulates_a_matmul_an_update_reads_kernel(a_ptr, b_ptr, o_ptr, trips, M: tl.constexpr,
                                                               N: tl.constexpr, K: tl.constexpr):
        pid, m, n = tl.program_id(0), tl.arange(0, M)[:, None], tl.arange(0, N)[None, :]
        a = tl.load(a_ptr + pid * M * K + m * K + tl.arange(0, K)[None, :])
        b = tl.load(b_ptr + tl.arange(0, K)[:, None] * N + n)
        c = tl.zeros((M, N), dtype=tl.float32)
        d = tl.zeros((M, N), dtype=tl.float32)
        i = 0
        while i < trips:
            if i >= pid:
                c = tl.dot(a, b, c)
                d = d * 0.5 + c
            i += 1
        tl.store(o_ptr + pid * M * N + m * N + n, d)

    return loop_while_accumulates_a_matmul_an_update_reads_kernel


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"a": torch.randn((PROGRAMS, M, K), generator=g).to(torch.bfloat16),
            "b": torch.randn((K, N), generator=g).to(torch.bfloat16)}


def reference(inputs):
    import torch
    d = torch.zeros((PROGRAMS, M, N))
    for pid in range(PROGRAMS):
        c = torch.zeros((M, N))
        for i in range(pid, TRIPS):
            c = c + inputs["a"][pid].float() @ inputs["b"].float()
            d[pid] = d[pid] * 0.5 + c
    return {"o": d}


SPEC = KernelSpec(
    name="loop_while_accumulates_a_matmul_an_update_reads_kernel", kernel=kernel,
    signature={"a_ptr": "*bf16", "b_ptr": "*bf16", "o_ptr": "*fp32", "trips": "i32", "M": "constexpr",
               "N": "constexpr", "K": "constexpr"},
    constexprs={"M": M, "N": N, "K": K},
    args=[Arg("a", IN, "bfloat16", (PROGRAMS, M, K)), Arg("b", IN, "bfloat16", (K, N)),
          Arg("o", OUT, "float32", (PROGRAMS, M, N))],
    grid=(PROGRAMS,), reference=reference, make_inputs=make_inputs, rtol=1e-4, atol=1e-4,
    extra={"scalar_args": [("trips", "int32_t")], "scalar_values": {"trips": TRIPS}},
)
