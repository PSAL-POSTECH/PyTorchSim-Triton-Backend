"""A column mean loaded once an outer trip and read in every trip of the loop beside it: with the tiles buffered, each
trip's compute is a loop of one trip, the first of which holds the mean's wait."""
from pytorchsim_triton_compiler.contract.kernel_spec import KernelSpec, Arg, IN, OUT

C, R = 320, 16384


def kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def load_beside_a_loop_read_in_each_trip(x_ptr, m_ptr, o_ptr, C: tl.constexpr, R: tl.constexpr, XB: tl.constexpr,
                                             RB: tl.constexpr):
        for start in range(0, C, XB):
            c = start + tl.arange(0, XB)[:, None]
            mean = tl.load(m_ptr + c, c < C)
            total = tl.zeros((XB, RB), tl.float32)
            for row in range(0, R, RB):
                r = row + tl.arange(0, RB)[None, :]
                d = tl.load(x_ptr + c + C * r, c < C, other=0.0).to(tl.float32) - mean
                total = tl.where(c < C, total + d * d, total)
            tl.store(o_ptr + c, tl.sum(total, 1)[:, None], c < C)

    return load_beside_a_loop_read_in_each_trip


def make_inputs(torch, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(R * C, generator=g).to(torch.bfloat16)
    return {"x": x, "m": x.reshape(R, C).float().mean(0)}


def reference(inputs):
    return {"o": (inputs["x"].reshape(R, C).float() - inputs["m"]).square().sum(0)}


SPEC = KernelSpec(
    name="load_beside_a_loop_read_in_each_trip", kernel=kernel,
    signature={"x_ptr": "*bf16", "m_ptr": "*fp32", "o_ptr": "*fp32", "C": "constexpr", "R": "constexpr",
               "XB": "constexpr", "RB": "constexpr"},
    constexprs={"C": C, "R": R, "XB": 128, "RB": 8192},
    args=[Arg("x", IN, "bfloat16", (R * C,)), Arg("m", IN, "float32", (C,)), Arg("o", OUT, "float32", (C,))],
    grid=(1,), reference=reference, make_inputs=make_inputs, rtol=1e-4,
)
