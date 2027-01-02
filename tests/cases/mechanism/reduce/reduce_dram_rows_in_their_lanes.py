"""Each row's sum of squares of x, T rows of H heads by C in DRAM, C stepping one element, kept in DRAM. T fills the
lanes and the DMA lays a tile over them in any way, so each lane sums the rows it holds. Breaks if C goes over the lanes,
where the sum is folded across them."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, Arg, KernelSpec

T, H, C = 256, 16, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_dram_rows_in_their_lanes(x_ptr, y_ptr, T: tl.constexpr, H: tl.constexpr, C: tl.constexpr):
        t, h, c = tl.arange(0, T)[:, None, None], tl.arange(0, H)[None, :, None], tl.arange(0, C)[None, None, :]
        x = tl.load(x_ptr + (t * H + h) * C + c)
        tl.store(y_ptr + tl.arange(0, T)[:, None] * H + tl.arange(0, H)[None, :], tl.sum(x * x, axis=2))

    return reduce_dram_rows_in_their_lanes


def make_inputs(torch, seed=0):
    return {"x": torch.randn(T, H, C, generator=torch.Generator().manual_seed(seed))}


def reference(inputs):
    return {"y": (inputs["x"] ** 2).sum(2)}


SPEC = KernelSpec(
    name="reduce_dram_rows_in_their_lanes", kernel=kernel,
    signature={"x_ptr": "*fp32", "y_ptr": "*fp32", "T": "constexpr", "H": "constexpr", "C": "constexpr"},
    constexprs={"T": T, "H": H, "C": C},
    args=[Arg("x", IN, "float32", (T, H, C)), Arg("y", OUT, "float32", (T, H))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-5, atol=1e-5,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.distributed_reduction": 0}},
)
