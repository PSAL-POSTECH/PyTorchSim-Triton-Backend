"""The q norm's sum of squares, each row's features on the lanes and the result's rows on the lanes too, 128 of one head
after another: the rows are transposed and folded in the lanes that hold the result, past a reshape of the result."""
from pytorchsim_triton_compiler.contract.kernel_spec import IN, INOUT, SCRATCHPAD, Arg, KernelSpec

S, H, W = 256, 16, 256


def _reduce_rows_of_a_slot():
    import triton
    import triton.language as tl

    @triton.jit
    def reduce_rows_of_a_slot(x_ptr, o_ptr, R: tl.constexpr, W: tl.constexpr, XBLOCK: tl.constexpr):
        for x0 in range(0, R, XBLOCK):
            x_0 = (x0 + tl.arange(0, XBLOCK))[:, None]
            v = tl.load(x_ptr + tl.arange(0, W)[None, :] + W * x_0).to(tl.float32)
            tl.store(o_ptr + x_0, tl.sum(v * v, 1)[:, None])
    return reduce_rows_of_a_slot


def _inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x": torch.randn(S * H * W, generator=g).to(torch.bfloat16), "o": torch.zeros(S * H)}


SPEC = KernelSpec(
    name="reduce_rows_of_a_slot", kernel=_reduce_rows_of_a_slot,
    signature={"x_ptr": "*bf16", "o_ptr": "*fp32", "R": "constexpr", "W": "constexpr", "XBLOCK": "constexpr"},
    constexprs=dict(R=S * H, W=W, XBLOCK=2048),
    args=[Arg("x", IN, "bfloat16", (S * H * W,), SCRATCHPAD, (S, H * W)),
          Arg("o", INOUT, "float32", (S * H,), SCRATCHPAD, (S, H))],
    grid=(1, 1, 1), parallel_axes=("x",), make_inputs=_inputs,
    reference=lambda d: {"o": (d["x"].float().reshape(S * H, W) ** 2).sum(1)})
