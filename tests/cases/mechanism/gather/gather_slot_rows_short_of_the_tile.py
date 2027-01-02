"""24 rows an index picks from a table in the scratchpad, in a tile of 32, written to DRAM, as Inductor writes a gather
whose index is a buffer. Breaks if the rows past the last whole 16 are left out."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

R, B, D = 24, 32, 256


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def gather_slot_rows_short_of_the_tile(i_ptr, x_ptr, y_ptr, R: tl.constexpr, B: tl.constexpr, D: tl.constexpr):
        r, d = tl.arange(0, B)[:, None], tl.arange(0, D)[None, :]
        i = tl.load(i_ptr + r, r < R)
        i = tl.where(i < 0, i + R, i)
        x = tl.load(x_ptr + (d + D * i), r < R).to(tl.float32)
        tl.store(y_ptr + (d + D * r), x, r < R)

    return gather_slot_rows_short_of_the_tile


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    i = torch.cat([torch.randperm(R, generator=g), torch.full((1024 - R,), R - 1)])
    return {"i": i.to(torch.int32), "x": torch.randn(R, D, generator=g).to(torch.bfloat16)}


def reference(inputs):
    return {"y": inputs["x"][inputs["i"][:R].long()]}


SPEC = KernelSpec(
    name="gather_slot_rows_short_of_the_tile", kernel=kernel,
    signature={"i_ptr": "*i32", "x_ptr": "*bf16", "y_ptr": "*bf16", "R": "constexpr", "B": "constexpr", "D": "constexpr"},
    constexprs={"R": R, "B": B, "D": D},
    args=[Arg("i", IN, "int32", (1024,), SCRATCHPAD),
          Arg("x", IN, "bfloat16", (R, D), SCRATCHPAD, readers=({"loops": [[D, 1]], "reduced": []},)),
          Arg("y", OUT, "bfloat16", (R, D), assigned=True)],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=0.0, atol=0.0,
)
