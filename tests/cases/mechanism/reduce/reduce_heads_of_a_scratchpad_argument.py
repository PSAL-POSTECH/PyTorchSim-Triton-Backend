"""Each head's sum of squares of x, a scratchpad tensor of 512 rows of 4 heads by 128 (Arg.sizes): the squares cross onto
the lanes once, from the order the slot holds a lane's elements in, and the sums are put in the order of theirs. Breaks
if x is copied out of its slot into the reduce's own order first."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, OUT, SCRATCHPAD, Arg, KernelSpec

T, H, C = 512, 4, 128


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_heads_of_a_scratchpad_argument(x_ptr, y_ptr, R: tl.constexpr, C: tl.constexpr):
        r, c = tl.arange(0, R), tl.arange(0, C)[None, :]
        x = tl.load(x_ptr + r[:, None] * C + c).to(tl.float32)
        tl.store(y_ptr + r, tl.sum(x * x, axis=1))

    return reduce_heads_of_a_scratchpad_argument


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(T * H * C, generator=g).to(torch.bfloat16)}


def reference(inputs):
    x = inputs["x"].float().reshape(T * H, C)
    return {"y": (x * x).sum(1)}


SPEC = KernelSpec(
    name="reduce_heads_of_a_scratchpad_argument", kernel=kernel,
    signature={"x_ptr": "*bf16", "y_ptr": "*fp32", "R": "constexpr", "C": "constexpr"},
    constexprs={"R": T * H, "C": C},
    args=[Arg("x", IN, "bfloat16", (T * H * C,), SCRATCHPAD, sizes=(T, H * C), strides=(H * C, 1)),
          Arg("y", OUT, "float32", (T * H,), SCRATCHPAD, sizes=(1, T, H, 1), strides=(T * H, H, 1, T * H))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-5, atol=1e-5,
    expect_ir={"2-target-independent.mlir": {"pytorchsim.convert_layout": 2}},
)
