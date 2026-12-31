"""Rows of x at i // 8, i loaded from DRAM, stored to DRAM with the columns over the lanes: the lanes compute the rows'
indices, a share each, and a convert gives the gather the whole, though the bf16 it loads is widened before the store.
Breaks if the arithmetic is made again whole in every lane, as an address made of ranges alone is."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

R, N, C = 512, 1024, 512


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def gather_index_computed_in_its_lanes(x_ptr, i_ptr, y_ptr, C: tl.constexpr, B: tl.constexpr):
        r = tl.program_id(0) * B + tl.arange(0, B)[:, None]
        c = tl.arange(0, C)[None, :]
        i = tl.load(i_ptr + r)
        row = tl.where(i < 0, ~(~i // 8), i // 8)
        tl.store(y_ptr + r * C + c, tl.load(x_ptr + (row * C + c)).to(tl.float32) * 2)

    return gather_index_computed_in_its_lanes


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(R, C, generator=g).to(torch.bfloat16), "i": torch.randint(0, 8 * R, (N,), generator=g)}


def reference(inputs):
    return {"y": inputs["x"][inputs["i"] // 8].float() * 2}


SPEC = KernelSpec(
    name="gather_index_computed_in_its_lanes", kernel=kernel,
    signature={"x_ptr": "*bf16", "i_ptr": "*i64", "y_ptr": "*fp32", "C": "constexpr", "B": "constexpr"},
    constexprs={"C": C, "B": 512},
    args=[Arg("x", IN, "bfloat16", (R, C)), Arg("i", IN, "int64", (N,)), Arg("y", OUT, "float32", (N, C))],
    grid=(2,), reference=reference, make_inputs=make_inputs, rtol=0, atol=0,
    expect_ir={"2-target-independent.mlir": {"memref<1x512xi64": 0}},
)
