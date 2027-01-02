"""Each program gathers the table rows its own 128 entries of `rows` name, `rows` in the scratchpad (Arg.memory). Breaks
if the DMA takes the entries from the start of `rows` and not from the program's."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

S, B, D, V = 2, 128, 64, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def gather_rows_in_the_scratchpad_by_programs(t_ptr, r_ptr, o_ptr, B: tl.constexpr, D: tl.constexpr):
        at = tl.program_id(0) * B + tl.arange(0, B)
        d = tl.arange(0, D)
        rows = tl.load(r_ptr + at)
        tl.store(o_ptr + at[:, None] * D + d[None, :], tl.load(t_ptr + rows[:, None] * D + d[None, :]))

    return gather_rows_in_the_scratchpad_by_programs


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"t": torch.randn(V, D, generator=g), "r": torch.randperm(V, generator=g)[:S * B].to(torch.int32)}


def reference(inputs):
    return {"o": inputs["t"].reshape(V, D)[inputs["r"].reshape(-1).long()]}


SPEC = KernelSpec(
    name="gather_rows_in_the_scratchpad_by_programs", kernel=kernel,
    signature={"t_ptr": "*fp32", "r_ptr": "*i32", "o_ptr": "*fp32", "B": "constexpr", "D": "constexpr"},
    constexprs={"B": B, "D": D},
    args=[Arg("t", IN, "float32", (V, D)), Arg("r", IN, "int32", (S * B,), SCRATCHPAD),
          Arg("o", OUT, "float32", (S * B, D))],
    grid=(S,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
